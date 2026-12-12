"""Признаки и правило выдачи Experiment 4."""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from avito_price_extraction import NONE
from avito_price_extraction.extraction import candidate_generator as generator
from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.models import cross_validation as cv
from avito_price_extraction.models import model_experiments as exp


TRANSPORT = "Transport"
RERANKER = exp.Config("Transport_Top2", (), C=1.0)
SWAP_THRESHOLD = 0.5
AGREEMENT = re.compile(r"^\W*(?:согласен|согласна|договорились|по\s+рукам)\b", re.I)
REFUSAL = re.compile(r"^\W*(?:нет|не\s+соглас(?:ен|на)|не\s+подходит|не\s+устраивает|не\s+договорились|дорого)\b", re.I)
QUALIFIED_AGREEMENT = re.compile(r"^\W*(?:но|ли|если|не)\b", re.I)
FEATURE_NAMES = (
    "score_gap", "second_score", "turn_direction", "turn_distance",
    "later_lower", "later_higher", "later_equal", "later_unknown",
    "repeat_delta", "seller_quote_agreement_delta", "offer_delta", "excluded_delta",
    "seller_acceptance_delta", "seller_refusal_delta",
)


@dataclass(frozen=True, slots=True)
class Chat:
    row_index: int
    chat_id: str
    messages: tuple[tuple[bool, str], ...]
    dialogue: features.Dialogue


class Occurrence(NamedTuple):
    position: int
    candidate: generator.Candidate
    score: float


def rank(chat, scores):
    candidates = chat.dialogue.candidates
    if len(candidates) != len(scores) or any(not 0 <= s <= 1 for s in scores):
        raise ValueError("Некорректные оценки кандидатов BEST")
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return tuple(Occurrence(i, candidates[i], float(scores[i])) for i in order)


def structural_pair(chat, ranked):
    if chat.dialogue.vertical != TRANSPORT or len(ranked) < 2:
        return None
    top, second = ranked[:2]
    if (top.candidate.message_index == second.candidate.message_index
            or top.candidate.text == second.candidate.text):
        return None
    return top, second


def eligible(pair, threshold):
    return pair is not None and all(item.score > threshold for item in pair)


def preference(pair, target):
    if target == NONE:
        return None
    first, second = (item.candidate.text == target for item in pair)
    return int(second) if first != second else None


def literal(candidate):
    # Сравниваем целые фрагменты с их измерительными суффиксами.
    # Префиксный символ валюты может лежать за левой границей генератора.
    prefix = candidate.left_context.rstrip()[-1:]
    currency = prefix if prefix in ("₽", "$", "€") else ""
    return currency + " ".join(candidate.text.casefold().split())


def non_scalar(candidate):
    return (candidate.range_lower or candidate.range_upper
            or features.RATE_SUFFIX.search(candidate.text) is not None
            or generator.RATE.match(candidate.right_context) is not None)


def amount(candidate, mention):
    if not non_scalar(mention) and not non_scalar(candidate):
        return features.explicit_amount(candidate)
    return None


def same_amount(first, second):
    return first is not None and first == second


def full_mentions(candidates):
    """По одному самому полному фрагменту на связную группу интервалов."""
    clusters = []
    end = -1
    for candidate in candidates:
        if candidate.start >= end:
            clusters.append([])
        clusters[-1].append(candidate)
        end = max(end, candidate.end)
    return [(max(items, key=lambda c: (c.end - c.start, -c.start)), items) for items in clusters]


def reaction(message):
    if REFUSAL.match(message):
        return False, True
    match = AGREEMENT.match(message)
    return bool(match and not QUALIFIED_AGREEMENT.match(message[match.end():])), False


def seller_quote(chat, candidate, mention, own_amount):
    turn = candidate.message_index
    if not turn or not chat.messages[turn - 1][0] or not reaction(chat.messages[turn][1])[0]:
        return False
    # Тот же разбор фрагментов в изолированной реплике продавца для признака.
    # Кандидаты, участвующие в выдаче, хранятся отдельно в Dialogue.
    quotes = full_mentions(generator.generate_candidates(
        ((False, chat.messages[turn - 1][1]),), TRANSPORT, features.EXTRACTION,
    ))
    if len(quotes) != 1:
        return False
    quote, _ = quotes[0]
    if quote.value is None or non_scalar(quote):
        return False
    return literal(quote) == literal(mention) or same_amount(amount(quote, quote), own_amount)


@dataclass(frozen=True, slots=True)
class PairSignals:
    vector: tuple[float, ...]
    later: str
    agreement: bool
    comparable: bool
    repeat: bool
    seller_acceptance: bool
    seller_refusal: bool


def pair_signals(chat, pair):
    by_turn = defaultdict(list)
    for candidate in chat.dialogue.candidates:
        by_turn[candidate.message_index].append(candidate)
    mentions = {turn: full_mentions(candidates) for turn, candidates in by_turn.items()}

    def signals(candidate):
        turn = candidate.message_index
        mention = next(m for m, items in mentions[turn] if candidate in items)
        repeats = sum(any(
            literal(mention) == literal(other) or same_amount(amount(mention, mention), amount(other, other))
            for other, _ in items
        ) for other_turn, items in mentions.items() if other_turn != turn)
        own_amount = amount(candidate, mention)
        agreement = seller_quote(chat, candidate, mention, own_amount)
        accepted = refused = False
        if turn + 1 < len(chat.messages) and chat.messages[turn + 1][0]:
            accepted, refused = reaction(chat.messages[turn + 1][1])
        return own_amount, (
            min(repeats, 3), agreement, bool(candidate.left_offer or candidate.right_offer),
            candidate.excluded_context, accepted, refused,
        )

    top, second = pair
    first_amount, first = signals(top.candidate)
    second_amount, other = signals(second.candidate)
    distance = second.candidate.message_index - top.candidate.message_index
    comparable = first_amount is not None and second_amount is not None and first_amount[0] == second_amount[0]
    relation = "unknown"
    if comparable:
        early, late = (first_amount[1], second_amount[1]) if distance > 0 else (second_amount[1], first_amount[1])
        relation = "lower" if late < early else "higher" if late > early else "equal"
    vector = (
        top.score - second.score, second.score, 1 if distance > 0 else -1, min(abs(distance), 10) / 10,
        *(int(relation == key) for key in ("lower", "higher", "equal", "unknown")),
        *(b - a for a, b in zip(first, other, strict=True)),
    )
    return PairSignals(vector, relation, first[1] or other[1], comparable, bool(first[0] or other[0]),
                       first[4] or other[4], first[5] or other[5])


def tops(ranked):
    return [(row[0].candidate, row[0].score) if row else (None, 0.0) for row in ranked]


@dataclass(frozen=True, slots=True)
class Training:
    threshold: float
    fit_rows: tuple[int, ...]
    matrix: np.ndarray
    labels: tuple[int, ...]


def prepare_training(chats, rankings, targets):
    ids = {chat.row_index for chat in chats}
    if len(ids) != len(chats) or ids != rankings.keys() or ids != targets.keys():
        raise ValueError("Калибровка требует полный внутренний OOF и метки только внешнего train")
    ranked = [rankings[c.row_index] for c in chats]
    part = exp.LabeledPart([c.dialogue for c in chats], [targets[c.row_index] for c in chats], [])
    threshold = exp.tune_threshold(part, tops(ranked))
    fit_rows, matrix, labels = [], [], []
    for chat, scored in zip(chats, ranked, strict=True):
        pair = structural_pair(chat, scored)
        if eligible(pair, threshold) and (label := preference(pair, targets[chat.row_index])) is not None:
            fit_rows.append(chat.row_index)
            matrix.append(pair_signals(chat, pair).vector)
            labels.append(label)
    return Training(threshold, tuple(fit_rows), np.array(matrix).reshape(-1, len(FEATURE_NAMES)), tuple(labels))


def fit_reranker(training):
    if set(training.labels) == {0, 1}:
        return cv.fit_lr(RERANKER, training.matrix, training.labels)
    return None


@dataclass(frozen=True, slots=True)
class Decision:
    best: str
    variant: str
    threshold: float
    eligible: bool
    swapped: bool


def paired_decisions(chats, rankings, model, tau_a, tau_star):
    """Общий прогноз предпочтения используется в двух независимых политиках выдачи."""
    pairs = [structural_pair(chat, ranked) for chat, ranked in zip(chats, rankings, strict=True)]
    selected = [i for i, pair in enumerate(pairs) if pair is not None]
    prefer_second = set()
    if model is not None and selected:
        matrix = [pair_signals(chats[i], pairs[i]).vector for i in selected]
        for i, prob in zip(selected, model.predict_proba(matrix)[:, 1], strict=True):
            if prob > SWAP_THRESHOLD:
                prefer_second.add(i)

    decisions = {}
    for regime, threshold in (("A", tau_a), ("B", tau_star)):
        control = features.choose_answers(tops(rankings), threshold)
        decisions[regime] = []
        for i, (best, pair) in enumerate(zip(control, pairs, strict=True)):
            allowed = eligible(pair, threshold)
            swapped = allowed and i in prefer_second
            variant = pair[1].candidate.text if swapped else best
            if ((best == NONE) != (variant == NONE) or (best != variant) != swapped
                    or (swapped and best != pair[0].candidate.text)):
                raise ValueError("Нарушена общая маска или границы двух кандидатов")
            decisions[regime].append(Decision(best, variant, threshold, allowed, swapped))
    return decisions
