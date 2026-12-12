import pytest

from avito_price_extraction import NONE
from avito_price_extraction.data.dialogue_data import Row, parse_payload, signature, split_train
from avito_price_extraction.evaluation.metrics import metric
from avito_price_extraction.extraction.baseline import candidates, predict


def test_task_metric_example():
    labels = {
        "007": ("Goods", "13 тысяч"), "008": ("Goods", NONE),
        "009": ("Goods", "8.5к"), "010": ("Goods", "шесть сотен"),
        "011": ("Goods", NONE), "t": ("Transport", "1 млн"),
        "r1": ("Realty", "20к"), "r2": ("Realty", "21к"),
        "s1": ("Services", "200"), "s2": ("Services", "210"),
    }
    predictions = {
        "s2": "220", "s1": "200", "r2": "22к", "r1": "20к", "t": "1 млн",
        "011": NONE, "010": NONE, "009": "8к", "008": "1 лям", "007": "13 тысяч",
    }
    scores = metric(labels, predictions)
    assert scores["verticals"]["Goods"] == {
        "P": 3, "T": 3, "C": 1, "precision": 1/3, "recall": 1/3, "f1": 1/3,
    }
    assert scores["macro_f1"] == pytest.approx(7/12)


@pytest.mark.parametrize("price", ["12500", "12,5К", "12,5к ", "12,5 к", NONE])
def test_metric_requires_exact_text(price):
    score = metric({"007": ("Goods", "12,5к")}, {"007": price})
    assert score["macro_f1"] == 0
    assert score["verticals"]["Goods"]["P"] == (price != NONE)
    assert score["verticals"]["Goods"]["T"] == 1
    assert score["verticals"]["Services"] == dict.fromkeys(
        ("P", "T", "C", "precision", "recall", "f1"), 0)


def test_metric_rejects_bad_submission():
    with pytest.raises(ValueError):
        metric({"007": ("Goods", NONE)}, {"7": NONE})
    with pytest.raises(ValueError):
        metric({"007": ("Goods", NONE)}, {"007": ""})


def test_baseline_preserves_upper_bound_and_ignores_seller():
    messages = parse_payload(
        '[{"side": false, "text": "За 10–12,5К заберу?"}, '
        '{"side": true, "text": "За 20к отдам"}]'
    )
    assert predict(candidates(text for side, text in messages if not side)) == "12,5К"
    assert predict(candidates(["Доставка за 500 р.", "Торг возможен?"])) == NONE


def test_group_split_keeps_connected_rows_together():
    def row(index, chat_id, text):
        messages = ((False, text),)
        return Row(index, chat_id, "Goods", messages, NONE, signature(messages))

    rows = [row(0, "a", "Первый"), row(1, "a", "Второй"), row(2, "b", " ВТОРОЙ ")]
    rows += [row(i, str(i), str(i)) for i in range(3, 10)]
    parts, removed = split_train(rows, [])
    assert not removed
    assert any({0, 1, 2} <= set(indices) for indices in parts.values())
    parts, removed = split_train(rows, [row(0, "val", "Первый")])
    assert removed == {"validation_overlap": 3}
    assert set(parts["fit"] + parts["dev"]) == set(range(3, 10))
