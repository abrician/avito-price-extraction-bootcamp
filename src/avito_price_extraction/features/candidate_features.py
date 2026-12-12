"""Текстовые и числовые признаки кандидатов, ранжирование внутри диалога."""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from avito_price_extraction import NONE
from avito_price_extraction.extraction import candidate_generator as generator


EXTRACTION = "composite"
CONTEXT_LENGTH = 120
TOKENS = r"(?u)\w+|[^\w\s]"
DIGITS = re.compile(r"\d+")
OFFER_FLAGS = (
    "left_offer", "right_offer", "excluded_context", "standalone", "range_lower",
    "range_upper", "legacy_keep",
)
TOPICS = {
    "delivery": re.compile(r"\b(?:достав\w*|пересыл\w*|отправ\w*)", re.I),
    "discount": re.compile(r"\b(?:скид\w*|уступ\w*|сброс\w*)", re.I),
    "exchange": re.compile(r"\b(?:обмен\w*|доплат\w*)", re.I),
}
FORMATS = {
    "space": re.compile(r"\s"),
    "fraction_or_groups": re.compile(r"\d[.,]\d"),
    "currency": re.compile(rf"(?<![а-яa-z])(?:{generator.CURRENCY})(?![а-яa-z])", re.I),
    "range": re.compile(r"[-–—−]|\bдо\b", re.I),
}


@dataclass(frozen=True, slots=True)
class Dialogue:
    vertical: str
    message_count: int
    candidates: tuple[generator.Candidate, ...]

    @classmethod
    def from_messages(cls, messages, vertical):
        return cls(vertical, len(messages), tuple(generator.generate_candidates(messages, vertical, EXTRACTION)))


def mask_digits(text):
    return DIGITS.sub("0", text)


def marked_message(candidate):
    left = mask_digits(candidate.left_context[-CONTEXT_LENGTH:])
    right = mask_digits(candidate.right_context[:CONTEXT_LENGTH])
    shape = re.sub(r"\d", "0", candidate.text)
    return f"{left} zzpricebeginzz {shape} zzpriceendzz {right}"


def neighbor_text(candidate):
    parts = []
    for direction, message in (("prev", candidate.previous_message), ("next", candidate.next_message)):
        if message is None:
            parts.append(f"{direction}_missing")
            continue
        seller, text = message
        window = text[-CONTEXT_LENGTH:] if direction == "prev" else text[:CONTEXT_LENGTH]
        side = f"{direction}_{'seller' if seller else 'buyer'}"
        parts.append(side)
        parts.extend(f"{side}_{token}" for token in re.findall(TOKENS, mask_digits(window)))
    return " ".join(parts)


def log_amount(amount):
    # Ограничиваем диапазон перед переводом Decimal в float. Пропуски отмечаем отдельно.
    return math.log10(1 + float(min(max(amount, 0), 10**15))) / 6 if amount is not None else 0.0


def relative_values(candidates, field):
    values = sorted({value for candidate in candidates if (value := getattr(candidate, field)) is not None})
    ranks = {value: index / max(len(values) - 1, 1) for index, value in enumerate(values)}
    return ranks, max(values, default=None)


def structured_rows(dialogue):
    candidates = dialogue.candidates
    message_counts = Counter(candidate.message_index for candidate in candidates)
    repeats = Counter(candidate.text for candidate in candidates)
    ranks, largest = relative_values(candidates, "value")
    mantissa_ranks, _ = relative_values(candidates, "mantissa")
    for index, candidate in enumerate(candidates):
        value = candidate.value
        mantissa = candidate.mantissa
        length = len(candidate.text)
        message_length = candidate.start + length + len(candidate.right_context)
        features = {
            "vertical": dialogue.vertical,
            "source": candidate.source,
            "length": math.log1p(length),
            "digit_count": math.log1p(sum(char.isdecimal() for char in candidate.text)),
            "has_letters": float(any(char.isalpha() for char in candidate.text)),
            "message_index": math.log1p(candidate.message_index),
            "message_position": candidate.message_index / max(dialogue.message_count - 1, 1),
            "message_count": math.log1p(dialogue.message_count),
            "start_position": candidate.start / max(message_length, 1),
            "end_position": candidate.end / max(message_length, 1),
            "left_length": math.log1p(candidate.start),
            "right_window_length": math.log1p(len(candidate.right_context)),
            "candidate_position": index / max(len(candidates) - 1, 1),
            "candidate_count": math.log1p(len(candidates)),
            "message_candidate_count": math.log1p(message_counts[candidate.message_index]),
            "same_text_count": math.log1p(repeats[candidate.text]),
            "value_log": log_amount(value),
            "value_missing": float(value is None),
            "mantissa_log": log_amount(mantissa),
            "mantissa_missing": float(mantissa is None),
            "scale_ambiguous": float(candidate.scale_ambiguous),
            "value_rank": ranks.get(value, 0.0),
            "mantissa_rank": mantissa_ranks.get(mantissa, 0.0),
            "max_value": float(value is not None and value == largest),
            "value_gap": log_amount(largest) - log_amount(value) if value is not None else 0.0,
        }
        features.update({name: float(getattr(candidate, name)) for name in OFFER_FLAGS})
        features.update({name: float(bool(pattern.search(candidate.text)))
                         for name, pattern in FORMATS.items()})
        nearby = f"{candidate.left_context[-40:]} {candidate.right_context[:40]}"
        features.update({name: float(bool(pattern.search(nearby))) for name, pattern in TOPICS.items()})
        yield features


CURRENCY = re.compile(rf"(?<![а-яa-z])({generator.THOUSAND_RUBLES}|{generator.CURRENCY})\s*$", re.I)
RUBLES = re.compile(rf"{generator.THOUSAND_RUBLES}|{generator.RUBLES}", re.I)
RATE_SUFFIX = re.compile(generator.RATE.pattern + r"$", re.I)


def explicit_amount(candidate):
    """Цена и валюта для сравнения. Периодические ставки оставляем неизвестными."""
    if (candidate.value is None or RATE_SUFFIX.search(candidate.text)
            or generator.RATE.match(candidate.right_context)):
        return None
    match = CURRENCY.search(candidate.text)
    if not match:
        # Учитываем явный знак непосредственно перед числом.
        prefix = candidate.left_context.rstrip()
        if prefix[-1:] in ("₽", "$", "€"):
            currency = prefix[-1]
        else:
            return None
    else:
        currency = match[1].casefold()
    if RUBLES.fullmatch(currency):
        currency = "₽"
    elif currency in ("$", "usd") or currency.startswith("доллар"):
        currency = "$"
    elif currency in ("€", "eur", "евро"):
        currency = "€"
    else:
        return None
    return currency, candidate.value


def mentions(candidates):
    """Представители связных групп пересекающихся интервалов одной реплики."""
    clusters = []
    end = -1
    for candidate in candidates:
        if candidate.start >= end:
            clusters.append([])
            end = candidate.end
        clusters[-1].append(candidate)
        end = max(end, candidate.end)
    return [
        max(cluster, key=lambda c: (c.value is not None, c.end - c.start, -c.start))
        for cluster in clusters
    ]


def cross_message_rows(dialogues):
    for dialogue in dialogues:
        messages = defaultdict(list)
        for candidate in dialogue.candidates:
            messages[candidate.message_index].append(candidate)
        indices = sorted(messages)
        reps = [mentions(messages[i]) for i in indices]
        for i, index in enumerate(indices):
            neighbors = (("prev", reps[i - 1][-1] if i else None),
                         ("next", reps[i + 1][0] if i + 1 < len(reps) else None))
            for candidate in messages[index]:
                own = explicit_amount(candidate)
                offer = int(candidate.left_offer or candidate.right_offer)
                tokens = []
                for direction, other in neighbors:
                    if other is None:
                        tokens.append(f"{direction}_missing")
                        continue
                    amount = explicit_amount(other)
                    relation = "unknown"
                    if own is not None and amount is not None and own[0] == amount[0]:
                        relation = ("greater" if own[1] > amount[1] else
                                    "less" if own[1] < amount[1] else "equal")
                    other_offer = int(other.left_offer or other.right_offer)
                    tokens.append(f"{direction}_{relation}_{offer}_{other_offer}")
                yield " ".join(tokens)


def feature_rows(dialogues, block):
    if block == "cross_message":
        return cross_message_rows(dialogues)
    if block == "structured":
        return (features for dialogue in dialogues for features in structured_rows(dialogue))
    render = neighbor_text if block == "neighbors" else marked_message
    return (render(candidate) for dialogue in dialogues for candidate in dialogue.candidates)


def make_encoder(block):
    if block == "cross_message":
        return TfidfVectorizer(ngram_range=(1, 1))
    if block == "structured":
        return DictVectorizer(sparse=True, dtype=np.float64)
    if block == "chars":
        return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                               max_features=100_000, sublinear_tf=True)
    if block in ("words", "neighbors"):
        return TfidfVectorizer(token_pattern=TOKENS, ngram_range=(1, 3), min_df=2,
                               max_features=65_000, sublinear_tf=True)
    raise ValueError("Неизвестный блок признаков")


def transform_blocks(dialogues, encoders):
    return {name: encoder.transform(feature_rows(dialogues, name)).tocsr()
            for name, encoder in encoders.items()}


def combine_blocks(matrices, blocks):
    return matrices[blocks[0]] if len(blocks) == 1 else hstack(
        [matrices[name] for name in blocks], format="csr",
    )


def top_candidates(dialogues, probabilities):
    """При равенстве оценок сохраняется первое вхождение в порядке генерации."""
    if len(probabilities) != sum(len(dialogue.candidates) for dialogue in dialogues):
        raise ValueError("Число оценок не совпадает с числом кандидатов")
    offset = 0
    result = []
    for dialogue in dialogues:
        end = offset + len(dialogue.candidates)
        if end == offset:
            result.append((None, 0.0))
        else:
            index = int(np.argmax(probabilities[offset:end]))
            result.append((dialogue.candidates[index], float(probabilities[offset + index])))
        offset = end
    return result


def choose_answers(best, threshold):
    return [candidate.text if candidate is not None and score > threshold else NONE
            for candidate, score in best]


def predict_dialogues(dialogues, model):
    if not any(dialogue.candidates for dialogue in dialogues):
        return [NONE] * len(dialogues)
    matrices = transform_blocks(dialogues, model["encoders"])
    matrix = combine_blocks(matrices, model["blocks"])
    best = top_candidates(dialogues, model["classifier"].predict_proba(matrix)[:, 1])
    return choose_answers(best, model["threshold"])
