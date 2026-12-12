import csv
import json

import numpy as np
import pytest

from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.models import inference
from avito_price_extraction.postprocessing import price_rules as rules


def assess(*messages, scores):
    dialogue = features.Dialogue.from_messages(messages, "Goods")
    values = [scores.get(candidate.text, 0.1) for candidate in dialogue.candidates]
    return rules.answer_variants(dialogue, values, 0.5)


@pytest.mark.parametrize(("text", "span", "expected"), [
    ("За 10–12,5К заберу?", "10–12,5К", "12,5К"),
    ("Бюджет 20 до 25 тыс", "20 до 25 тыс", "25 тыс"),
    ("Могу 1200-1800", "1200-1800", "1800"),
    ("Могу 12-18", "12-18", "12-18"),
    ("Могу 1 млн 200 тыс", "1 млн 200 тыс", "1 млн 200 тыс"),
    ("Пробег 20–25 тыс", "20–25 тыс", "20–25 тыс"),
    ("Доставка за 20–25 тыс", "20–25 тыс", "20–25 тыс"),
    ("Бюджет 20 usd–25 евро", "20 usd–25 евро", "20 usd–25 евро"),
    ("Бюджет 30–25 тыс", "30–25 тыс", "30–25 тыс"),
])
def test_range(text, span, expected):
    result = assess((False, text), scores={span: 0.8})
    assert result["original"] == span
    assert result["range"] == expected


@pytest.mark.parametrize("offers", [("1200", "1800"), ("1800", "1200")])
def test_maximum_is_independent_of_order_when_offers_are_comparable(offers):
    result = assess((False, f"За {offers[0]} заберу"), (True, "За 90000 отдам"),
                    (False, f"За {offers[1]} заберу"), (False, "Доставка 2000"),
                    scores={"1200": 0.9, "1800": 0.8, "2000": 0.7})
    assert result["original"] == "1200"
    assert result["maximum"] == "1800"


@pytest.mark.parametrize(("first", "second", "score"), [
    ("1200 руб", "1800 usd", 0.8),
    ("1200", "18", 0.8),
    ("1200", "1800", 0.5),
])
def test_maximum_leaves_uncomparable_or_rejected_alternative(first, second, score):
    result = assess((False, f"За {first} заберу"), (False, f"За {second} заберу"),
                    scores={first: 0.9, second: score})
    assert result["maximum"] == first


@pytest.mark.parametrize(("clause", "amount"), [
    ("Доставка за 500 р.", "500 р"),
    ("Скидка 600 рублей", "600 рублей"),
    ("При обмене доплачу 7000", "7000"),
    ("Пробег 15000 км?", "15000"),
])
def test_ancillary_filters_the_amount_and_preserves_offer_in_same_message(clause, amount):
    scores = {amount: 0.9, "1200": 0.8}
    alone = assess((False, clause), scores=scores)
    mixed = assess((False, f"За 1200 заберу. {clause}"), scores=scores)
    assert alone["original"] == mixed["original"] == amount
    assert alone["ancillary"] == "NONE"
    assert mixed["ancillary"] == "1200"


def test_ancillary_leaves_a_purchase_price_with_delivery_included():
    result = assess((False, "За 1200 заберу с доставкой"), scores={"1200": 0.9})
    assert result["ancillary"] == "1200"


def test_csv_range_mode_preserves_id_exact_slice_and_threshold(tmp_path, monkeypatch):
    def score_full_range(dialogues, model):
        return features.top_candidates(
            dialogues, np.array([0.8 if c.source == "composite" else 0.1
                                 for dialogue in dialogues for c in dialogue.candidates]),
        )

    monkeypatch.setattr(inference, "top_scores", score_full_range)
    source, control, fixed = (tmp_path / name for name in ("in.csv", "control.csv", "fixed.csv"))
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("chat_id", "vertical", "payload"))
        for chat_id, vertical in [("007", "Goods"), ("008", "Transport")]:
            writer.writerow((chat_id, vertical, json.dumps([{"side": False, "text": "За 10–12,5К заберу?"}])))
    model = {"thresholds": {"Goods": 0.5, "Transport": 0.8}}
    inference.predict_csv(source, control, model)
    inference.predict_csv(source, fixed, model, answer_prices=rules.range_answers)
    assert control.read_text(encoding="utf-8").splitlines() == [
        "chat_id,target_price", '007,"10–12,5К"', "008,NONE",
    ]
    assert fixed.read_text(encoding="utf-8").splitlines() == [
        "chat_id,target_price", '007,"12,5К"', "008,NONE",
    ]
