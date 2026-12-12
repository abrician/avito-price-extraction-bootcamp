import csv
import gzip
import json
from dataclasses import asdict, replace

import pytest
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression

from avito_price_extraction import NONE, SEED
from avito_price_extraction.data import dialogue_data
from avito_price_extraction.extraction import candidate_generator as generator
from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.models import model_experiments as experiments


def dialogue(text, vertical="Goods"):
    return features.Dialogue.from_messages(((False, text),), vertical)


def part(dialogues, targets):
    labels = [label for item, target in zip(dialogues, targets, strict=True)
              for label in generator.candidate_labels(item.candidates, target)]
    return experiments.LabeledPart(dialogues, targets, labels)


def test_marked_spans_distinguish_positions_and_overlapping_boundaries():
    item = dialogue("За 12,5к возьму, доставка 450.")
    candidates = {c.text: c for c in item.candidates}
    assert features.marked_message(candidates["12,5к"]) == (
        "За  zzpricebeginzz 00,0к zzpriceendzz  возьму, доставка 0."
    )
    assert features.marked_message(candidates["12,5"]) == (
        "За  zzpricebeginzz 00,0 zzpriceendzz к возьму, доставка 0."
    )
    assert "доставка  zzpricebeginzz 000 zzpriceendzz" in features.marked_message(candidates["450"])
    other_amounts = dialogue("За 78,3к возьму, доставка 987.")
    assert features.marked_message(candidates["12,5к"]) == features.marked_message(
        next(c for c in other_amounts.candidates if c.text == "78,3к")
    )


def test_neighbor_features_encode_direction_and_side_and_mask_digits():
    item = features.Dialogue.from_messages(((True, "Цена 5200"), (False, "За 5000 заберу"),
                                         (False, "Готов забрать сегодня")), "Goods")
    assert features.neighbor_text(item.candidates[0]).split() == [
        "prev_seller", "prev_seller_Цена", "prev_seller_0", "next_buyer", "next_buyer_Готов",
        "next_buyer_забрать", "next_buyer_сегодня",
    ]
    assert features.neighbor_text(dialogue("За 5000 заберу").candidates[0]) == "prev_missing next_missing"


def test_structured_missing_values_and_context_do_not_filter_candidates():
    item = dialogue("доставка 50, предложу 5000")
    small, large = list(features.structured_rows(item))
    assert small["value_missing"] == 1 and small["value_log"] == 0
    assert small["scale_ambiguous"] == 1
    assert small["excluded_context"] == small["delivery"] == 1
    assert large["max_value"] == large["mantissa_rank"] == 1
    no_mantissa = replace(item.candidates[0], mantissa=None)
    row = list(features.structured_rows(replace(item, candidates=(no_mantissa,))))[0]
    assert row["mantissa_missing"] == 1 and row["mantissa_rank"] == row["mantissa_log"] == 0


def test_fit_encoders_do_not_learn_dev_vocabulary_categories_or_idf():
    fit_dialogue = features.Dialogue.from_messages(((True, "разрешённое"), (False, "Продам сейчас 5000")), "Goods")
    dev_dialogue = features.Dialogue.from_messages(((True, "гиперборея"), (False, "Зюзя 7000")), "Services")
    fit = part([fit_dialogue] * 4 + [dialogue("Исключительный 7000")] * 3, [NONE] * 7)
    dev = part([dev_dialogue] * 4, ["7000"] * 4)
    encoders, fit_blocks, dev_blocks, _ = experiments.fit_feature_blocks(fit, dev)
    words = encoders["words"]
    assert words.idf_[words.vocabulary_["продам"]] > 1
    assert "зюзя" not in words.vocabulary_
    assert "зюз" not in encoders["chars"].vocabulary_
    assert "prev_seller_гиперборея" not in encoders["neighbors"].vocabulary_
    assert "vertical=Services" not in encoders["structured"].vocabulary_
    assert all(issparse(matrix) for matrix in (*fit_blocks.values(), *dev_blocks.values()))


def test_export_labels_are_separate_and_check_repeated_and_uncovered_targets(tmp_path):
    messages = ((False, "За 5000, максимум 5000."),)
    candidates = list(generator.generate_candidates(messages, "Goods"))
    records = [asdict(candidate) for candidate in candidates]
    row = dialogue_data.Row(7, "secret-id", "Goods", messages, "5000", None)
    for suffix, record in (("features", {"row_index": 7, "vertical": "Goods", "candidates": records}),
                           ("labels", {"row_index": 7, "has_price": True, "candidate_labels": [1, 1]})):
        with gzip.open(tmp_path / f"fit_{suffix}.jsonl.gz", "wt", encoding="utf-8") as stream:
            stream.write(json.dumps(record, default=str) + "\n")
    loaded = experiments.read_export("fit", tmp_path, {7: row})
    assert loaded.candidate_labels == [1, 1]
    assert loaded.dialogues == [features.Dialogue.from_messages(messages, "Goods")]
    with pytest.raises(ValueError, match="расходится"):
        experiments.read_export("fit", tmp_path, {7: replace(row, target="6000")})
    unlabeled_features = part(loaded.dialogues, ["6000"])
    assert unlabeled_features.dialogues == loaded.dialogues
    assert unlabeled_features.candidate_labels == [0, 0]
    assert experiments.partition_stats(unlabeled_features)["counts"]["all"]["positive_uncovered"] == 1


def test_choose_answers_scores_all_occurrences_and_uses_strict_threshold():
    items = [dialogue("5000 или 6000, за 5000"), dialogue("добрый день"), dialogue("За 9000")]
    best = features.top_candidates(items, [0.2, 0.8, 0.9, 0.5])
    assert best[0][0] == items[0].candidates[2]
    assert features.choose_answers(best, 0.5) == ["5000", "NONE", "NONE"]
    tied = features.top_candidates([items[0]], [0.8, 0.8, 0.2])
    assert tied[0][0] == items[0].candidates[0]


def test_threshold_matches_official_metric_and_keeps_empty_dialogues():
    items = [dialogue("12000"), dialogue("без чисел", "Services"), dialogue("20", "Services"),
             dialogue("25", "Services"), dialogue("5000", "Transport")]
    labeled = part(items, ["12000", "100", "20", "NONE", "NONE"])
    best = features.top_candidates(items, [0.9, 0.4, 0.3, 0.4])
    threshold = experiments.tune_threshold(labeled, best)
    assert 0.3 <= threshold < 0.4
    scores = [experiments.official_metric(labeled, features.choose_answers(best, cut))
              for cut in (threshold, 0, 0.3, 0.4, 0.9, 1)]
    assert scores[0]["macro_f1"] == max(score["macro_f1"] for score in scores)
    assert scores[0]["verticals"]["Services"]["T"] == 2
    assert scores[0]["verticals"]["Services"]["C"] == 1


def test_error_counts_separate_boundary_selection_false_prices_and_abstention():
    items = [dialogue("За 12,5к"), dialogue("5000 и 9000"), dialogue("8000"), dialogue("6000"),
             dialogue("без чисел")]
    targets = ["12,5к", "5000", NONE, "6000", "7000"]
    best = features.top_candidates(items, [0.9, 0.4, 0.1, 0.9, 0.9, 0.4])
    errors = experiments.diagnose_errors(part(items, targets), best, 0.5)["all"]
    assert errors == {"wrong_boundary_covered": 1, "wrong_candidate_covered": 1, "false_price": 1,
                      "abstained_correct_top": 1, "abstained_no_candidates": 1}


def test_predict_csv_preserves_ids_and_prices_and_ignores_target(tmp_path):
    positive = "За 12,5к заберу"
    negative = "Доставка 2500"
    fit = part([dialogue(positive), dialogue(negative)] * 4, ["12,5к", "NONE"] * 4)
    encoder = features.make_encoder("words")
    matrix = encoder.fit_transform(features.feature_rows(fit.dialogues, "words"))
    classifier = LogisticRegression(solver="liblinear", C=10, random_state=SEED)
    classifier.fit(matrix, fit.candidate_labels)
    model = {"encoders": {"words": encoder}, "blocks": ("words",), "classifier": classifier, "threshold": 0.5}
    source, destination = tmp_path / "input.csv", tmp_path / "answer.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("chat_id", "vertical", "payload", "target"))
        writer.writerows((chat_id, "Goods", json.dumps([{"side": False, "text": message}]), target)
                         for chat_id, message, target in (("007", positive, "NONE"), ("042", positive, "6000"),
                                                          ("012", "добрый день", "9000")))
    assert experiments.predict_csv(source, destination, model) == 3
    with destination.open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream)) == [["chat_id", "target_price"], ["007", "12,5к"],
                                            ["042", "12,5к"], ["012", "NONE"]]
    assert '007,"12,5к"' in destination.read_text(encoding="utf-8")
