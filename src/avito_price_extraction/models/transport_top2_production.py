"""Опциональная production-обёртка BEST Stage 4.2 с Transport Top-2."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from avito_price_extraction import NONE
from avito_price_extraction.data.dialogue_data import parse_payload
from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.models import inference
from avito_price_extraction.models import transport_top2 as top2
from avito_price_extraction.models import transport_top2_artifact as artifact
from avito_price_extraction.paths import ARTIFACTS_DIR


STAGE = ARTIFACTS_DIR / "stage4"


@dataclass(frozen=True, slots=True)
class Status:
    mode: str
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class Batch:
    status: Status
    tops: tuple
    decisions: tuple[top2.Decision, ...]
    transport_rankings: dict[int, tuple[top2.Occurrence, ...]]


def read_chats(source):
    chats, seen = [], set()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream, strict=True)):
            chat_id = row["chat_id"]
            if chat_id is None or not chat_id.strip() or chat_id in seen:
                raise ValueError("Ожидались уникальные непустые chat_id")
            seen.add(chat_id)
            messages = parse_payload(row["payload"])
            chats.append(top2.Chat(i, chat_id, messages, features.Dialogue.from_messages(messages, row["vertical"])))
    return chats


def buyer_slice(chat, candidate):
    if not 0 <= candidate.message_index < len(chat.messages):
        return False
    seller, message = chat.messages[candidate.message_index]
    return (not seller and 0 <= candidate.start < candidate.end <= len(message)
            and message[candidate.start:candidate.end] == candidate.text)


def transport_pairs(chats, scores, threshold):
    """Использует первые два вхождения из исходных scores BEST."""
    rankings, pairs = {}, {}
    offset = 0
    for i, chat in enumerate(chats):
        end = offset + len(chat.dialogue.candidates)
        if chat.dialogue.vertical == top2.TRANSPORT:
            ranked = top2.rank(chat, scores[offset:end])
            rankings[i] = ranked
            pair = top2.structural_pair(chat, ranked)
            if top2.eligible(pair, threshold):
                pairs[i] = pair
        offset = end
    if offset != len(scores):
        raise ValueError("Число оценок BEST расходится с числом кандидатов")
    return rankings, pairs


class TransportTop2Inference:
    def __init__(self, best, reranker, status):
        self.best = best
        self.reranker = reranker
        self.status = status

    @classmethod
    def load(cls, *, transport_top2_enabled=False, artifact_dir=None, stage=STAGE, require_reranker=False):
        if require_reranker and not transport_top2_enabled:
            raise artifact.ArtifactError("Запрошен обязательный активный режим Transport Top-2")
        best = inference.load_frozen(stage, "BEST")
        if not transport_top2_enabled:
            return cls(best, None, Status("disabled"))
        try:
            if artifact_dir is None:
                raise artifact.ArtifactError("Не указан каталог версии переранжировщика")
            binding = artifact.best_binding(stage)
            if best["thresholds"] != binding["thresholds"]:
                raise artifact.ArtifactError("Рабочие пороги BEST расходятся с привязкой артефакта")
            reranker = artifact.load_reranker(Path(artifact_dir), binding)
        except (OSError, ValueError, KeyError, TypeError) as error:
            if require_reranker:
                raise artifact.ArtifactError(f"Transport Top-2 обязателен: {error}") from error
            return cls(best, None, Status("fallback", str(error)))
        return cls(best, reranker, Status("enabled"))

    def predict(self, chats):
        chats = tuple(chats)
        dialogues = [chat.dialogue for chat in chats]
        thresholds = self.best["thresholds"]
        rankings, pairs, swaps = {}, {}, {}
        if self.reranker is None:
            tops = inference.top_scores(dialogues, self.best)
        else:
            scores = self.candidate_scores(dialogues)
            tops = features.top_candidates(dialogues, scores)
            rankings, pairs = transport_pairs(chats, scores, thresholds[top2.TRANSPORT])
            if pairs:
                matrix = np.asarray([top2.pair_signals(chats[i], pair).vector for i, pair in pairs.items()],
                                    dtype=np.float64)
                probabilities = self.reranker.predict_proba(matrix)[:, 1]
                for (i, pair), probability in zip(pairs.items(), probabilities, strict=True):
                    if not 0 <= probability <= 1:
                        raise ValueError("Некорректная вероятность Transport Top-2")
                    if probability > top2.SWAP_THRESHOLD:
                        swaps[i] = pair
        baseline = inference.answers(dialogues, tops, thresholds)
        decisions = []
        for i, (dialogue, best) in enumerate(zip(dialogues, baseline, strict=True)):
            variant = best
            if i in swaps:
                first, second = swaps[i]
                if (best == NONE or best != first.candidate.text or second.candidate.text == NONE
                        or not buyer_slice(chats[i], second.candidate)):
                    raise ValueError("Перестановка нарушает буквальность ответа или маску NONE")
                variant = second.candidate.text
            decisions.append(top2.Decision(best, variant, thresholds[dialogue.vertical], i in pairs, i in swaps))
        return Batch(self.status, tuple(tops), tuple(decisions), rankings)

    def candidate_scores(self, dialogues):
        if not any(dialogue.candidates for dialogue in dialogues):
            return np.empty(0, dtype=np.float64)
        blocks = features.transform_blocks(dialogues, self.best["encoders"])
        scores = self.best["classifier"].predict_proba(features.combine_blocks(blocks, self.best["blocks"]))[:, 1]
        if not np.all((0 <= scores) & (scores <= 1)):
            raise ValueError("Некорректные вероятности BEST")
        return scores
