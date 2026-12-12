from decimal import Decimal

import pytest

from avito_price_extraction import NONE
from avito_price_extraction.extraction.baseline import candidates as baseline_candidates
from avito_price_extraction.extraction.candidate_generator import CONFIGS, candidate_labels, generate_candidates


@pytest.mark.parametrize(("fragment", "expected"), [
    ("12,5К", "12500"),
    ("1.850.000", "1850000"),
    ("1.850.000,50", "1850000.50"),
    ("1\u202f250\u2009000 ₽", "1250000"),
    ("240 Т.Р.", "240000"),
    ("2,5 МЛН", "2500000"),
    ("2 м", None),
    ("Р", None),
    ("три миллиона", "3000000"),
    ("шесть сотен", "600"),
    ("двадцать пять", None),
    ("1 млн 200 тыс", "1200000"),
    ("30 тыс в месяц", "30000"),
    ("20–25 тыс", "25000"),
    ("1.500", None),
])
def test_formats(fragment, expected):
    results = {candidate.text: candidate for candidate in generate_candidates(
        ((False, f"За {fragment} готов купить"),), "Realty")}
    if fragment == "Р":
        assert fragment not in results
        return
    expected_value = Decimal(expected) if expected is not None else None
    assert results[fragment].value == expected_value
    assert results[fragment].scale_ambiguous == (expected_value is None)


def test_source_offsets_and_neighbor_messages():
    messages = ((True, "Возьмёте?"), (False, "🙂 За 12,5К ₽? И снова 12,5К"), (True, "Да"))
    candidates = list(generate_candidates(messages, "Goods"))
    for candidate in candidates:
        assert candidate.message_index == 1
        assert candidate.previous_message == messages[0]
        assert candidate.next_message == messages[2]
        assert candidate.text == messages[1][1][candidate.start:candidate.end]
        assert candidate.vertical == "Goods"
    hits = [candidate for candidate in candidates if candidate.text == "12,5К"]
    assert [candidate.start for candidate in hits] == [5, 22]
    assert sum(candidate_labels(candidates, "12,5К")) == 2
    assert sum(candidate_labels(candidates, NONE)) == 0


def test_context_flags_leave_candidates_for_ml():
    messages = ((False, "Доставка за 500 р."), (False, "За 10–20 тыс заберу?"))
    candidates = list(generate_candidates(messages, "Goods"))
    by_text = {candidate.text: candidate for candidate in candidates}
    assert by_text["500 р."].excluded_context
    assert not by_text["500 р."].legacy_keep
    assert by_text["10"].range_lower
    assert by_text["20 тыс"].range_upper
    assert by_text["20 тыс"].legacy_keep
    assert sum(candidate_labels(candidates, "500 р")) == 1


def test_configurations_preserve_legacy_spans():
    text = "За 8к возьму, доставка за 2 тыс. руб. Другой вариант 1.500.000"
    messages = ((False, text),)
    previous = set()
    for config in CONFIGS:
        candidates = list(generate_candidates(messages, "Goods", config))
        spans = {(candidate.start, candidate.end) for candidate in candidates}
        assert previous <= spans
        assert len(spans) == len(candidates)
        assert [candidate.text for candidate in candidates if candidate.legacy_keep] == [
            fragment for fragment, _, keep in baseline_candidates((text,)) if keep
        ]
        previous = spans
