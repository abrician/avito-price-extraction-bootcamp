import csv
import gzip
import json
from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from avito_price_extraction import NONE, VERTICALS
from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.models import transport_top2 as top2
from avito_price_extraction.models import transport_top2_experiment as experiment
from avito_price_extraction.models import transport_top2_report as report


def chat(i, *messages, vertical="Transport", chat_id=None):
    messages = tuple(m if isinstance(m, tuple) else (False, m) for m in messages)
    return top2.Chat(i, chat_id if chat_id is not None else f"synthetic-{i}", messages,
                     features.Dialogue.from_messages(messages, vertical))


def rank_texts(row, *ordered):
    scores = [0.05] * len(row.dialogue.candidates)
    for turn, text, score in ordered:
        i, = (i for i, c in enumerate(row.dialogue.candidates) if (c.message_index, c.text) == (turn, text))
        scores[i] = score
    return top2.rank(row, scores)


def fixed_probability(prob):
    return SimpleNamespace(predict_proba=lambda x: np.tile([1 - prob, prob], (len(x), 1)))


def test_rank_is_stable_and_pair_uses_two_occurrences_without_skipping():
    row = chat(1, "1000", "1000", "2000")
    ranked = top2.rank(row, [0.8, 0.8, 0.7])
    assert [r.position for r in ranked] == [0, 1, 2]
    assert top2.structural_pair(row, ranked) is None
    row = chat(2, "1000 или 2000", "3000")
    ranked = top2.rank(row, [0.8, 0.7, 0.6])
    assert top2.structural_pair(row, ranked) is None
    row = chat(3, "1000", (True, "Хорошо"), "2\u202f000")
    ranked = top2.rank(row, [0.8, 0.8])
    pair = top2.structural_pair(row, ranked)
    assert [(r.candidate.message_index, r.candidate.text) for r in pair] == [(0, "1000"), (2, "2\u202f000")]
    assert top2.structural_pair(row, ranked[:1]) is None
    assert top2.structural_pair(row, ()) is None
    with pytest.raises(ValueError):
        top2.rank(row, [0.8, float("nan")])


def test_calibrates_all_verticals_and_keeps_only_L_intersect_G_A():
    rows = [chat(i, "1000", "2000") for i in range(6)]
    rows += [chat(6 + k, "3000", vertical=v) for k, v in enumerate(VERTICALS) if v != "Transport"]
    rows += [chat(11, vertical="Services"), chat(12, "4000", vertical="Goods")]
    scores = [[0.9, 0.85], [0.9, 0.8], [0.9, 0.65], [0.9, 0.8], [0.4, 0.4], [0.9, 0.81]]
    scores += [[0.9]] * 3 + [[], [0.4]]
    labels = ["1000", "2000", "2000", NONE, "1000", "9999", "3000", "3000", "3000", "7777", NONE]
    targets = {c.row_index: v for c, v in zip(rows, labels, strict=True)}
    rankings = {c.row_index: top2.rank(c, s) for c, s in zip(rows, scores, strict=True)}
    training = top2.prepare_training(rows, rankings, targets)
    assert training.threshold == pytest.approx((0.9 + 0.4) / 2)
    assert training.fit_rows == (0, 1)
    assert training.labels == (0, 1)
    assert training.matrix[:, :2] == pytest.approx(np.array([[0.05, 0.85], [0.1, 0.8]]))
    assert training.matrix.shape[1] == len(top2.FEATURE_NAMES)
    assert top2.fit_reranker(training) is not None
    with pytest.raises(ValueError):
        top2.prepare_training(rows, rankings, targets | {999: NONE})


def test_bad_top1_calibration_uses_existing_empty_and_tie_policy():
    rows = [chat(i, "1000", vertical=v) for i, v in enumerate(VERTICALS)]
    rankings = {c.row_index: top2.rank(c, [0.8]) for c in rows}
    training = top2.prepare_training(rows, rankings, dict.fromkeys(rankings, NONE))
    assert training.threshold == 1
    assert training.matrix.shape == (0, len(top2.FEATURE_NAMES))
    assert top2.fit_reranker(training) is None

    # В Goods добавление ещё одной точной выдачи и двух ложных оставляет F1 равным.
    rows = [chat(i, "1000", vertical="Goods") for i in range(4)]
    rankings = {c.row_index: top2.rank(c, [0.9 if c.row_index == 0 else 0.5]) for c in rows}
    targets = dict(enumerate(["1000", "1000", NONE, NONE]))
    assert top2.prepare_training(rows, rankings, targets).threshold == pytest.approx(0.7)


@pytest.mark.parametrize("vertical", VERTICALS)
def test_prediction_can_only_swap_top2_and_preserves_literal_mask_and_scope(vertical):
    rows = [chat(1, "1 000", "2\u202f000", "3000", vertical=vertical),
            chat(2, "1000", "2000", vertical=vertical),
            chat(3, vertical=vertical), chat(4, "1000", vertical=vertical)]
    rankings = [top2.rank(c, s) for c, s in zip(rows, [[0.9, 0.8, 0.7], [0.8, 0.7], [], [0.7]], strict=True)]
    decisions = top2.paired_decisions(rows, rankings, fixed_probability(0.51), 0.7, 0.6)
    should_swap = vertical == "Transport"
    assert [d.best for d in decisions["A"]] == features.choose_answers(top2.tops(rankings), 0.7)
    assert decisions["A"][0].variant == ("2\u202f000" if should_swap else "1 000")
    assert decisions["A"][1].variant == "1000"  # s2 == tau_A
    assert decisions["A"][2].variant == decisions["A"][3].variant == NONE
    assert decisions["B"][1].variant == ("2000" if should_swap else "1000")
    for mode in decisions.values():
        assert all((d.best == NONE) == (d.variant == NONE) for d in mode)
        assert all(d.variant == d.best or d.variant == r[1].candidate.text
                   for d, r in zip(mode, rankings, strict=True))
    boundary = top2.paired_decisions(rows, rankings, fixed_probability(0.5), 0.7, 0.6)
    assert not any(d.swapped for d in boundary["A"] + boundary["B"])


def test_pair_features_use_full_mentions_roles_currency_and_negation():
    row = chat(1, "Возьму за 1 000 руб", (True, "Не согласен"), (True, "Цена 2 000 РУБ"),
               "Согласен, 2 000 руб", (True, "Договорились"), "поворот: 2 000 евро",
               "поворот: 2 000 руб", "поворот: 2 000 руб", "поворот: 2 000 руб", "поворот: 2 000 руб")
    ranked = rank_texts(row, (0, "1 000 руб", 0.9), (3, "2 000 руб", 0.8))
    signal = top2.pair_signals(row, top2.structural_pair(row, ranked))
    vector = dict(zip(top2.FEATURE_NAMES, signal.vector, strict=True))
    assert signal.later == "higher" and signal.comparable and signal.agreement
    assert vector["turn_direction"] == 1 and vector["turn_distance"] == 0.3
    assert vector["repeat_delta"] == 3
    assert vector["seller_refusal_delta"] == -1 and vector["seller_acceptance_delta"] == 1
    assert vector["seller_quote_agreement_delta"] == 1
    reverse = top2.pair_signals(row, (ranked[1], ranked[0]))
    assert reverse.later == "higher" and reverse.vector[2] == -1


@pytest.mark.parametrize(("messages", "later_text"), [
    (("1 000 руб", "2 000 евро"), "2 000 евро"),
    (("1 000 руб", "2 000 руб в час"), "2 000 руб"),
    (("1 000 руб", "1 500 - 2 000 руб"), "2 000 руб"),
    (("1 000 руб", "2к"), "2к"),
])
def test_incomparable_amounts_are_explicitly_unknown(messages, later_text):
    row = chat(1, *messages)
    ranked = rank_texts(row, (0, "1 000 руб", 0.9), (1, later_text, 0.8))
    signal = top2.pair_signals(row, top2.structural_pair(row, ranked))
    assert signal.later == "unknown" and not signal.comparable


@pytest.mark.parametrize(("seller", "quote", "reply"), [
    (True, "Цена 2 000 руб", "Не согласен, 2 000 руб"),
    (True, "Цена 2 000 руб", "Согласен ли он на 2 000 руб"),
    (True, "Цена 2 000 руб или 3 000 руб", "Согласен, 2 000 руб"),
    (True, "Цена 1 000 - 2 000 руб", "Согласен, 2 000 руб"),
    (False, "Цена 2 000 руб", "Согласен, 2 000 руб"),
])
def test_seller_quote_requires_one_unambiguous_preceding_seller_price(seller, quote, reply):
    row = chat(1, "1 000 руб", (seller, quote), reply)
    ranked = rank_texts(row, (0, "1 000 руб", 0.9), (2, "2 000 руб", 0.8))
    assert not top2.pair_signals(row, top2.structural_pair(row, ranked)).agreement


def synthetic_folds():
    chats, targets, groups = {}, {}, []
    strata = list(product(VERTICALS, (NONE, "1000", "2000")))
    batches = []
    for j in range(9):
        batch = []
        for vertical, target in strata:
            i = len(chats)
            chats[i] = chat(i, "могу 1000", (True, "скажите сумму"), "готов 2000", vertical=vertical)
            targets[i] = target
            batch.append(i)
            groups.append(i)
        batches.append(batch)
    universe = list(chats)

    def split(population, held):
        train = [i for i in population if i not in set(held)]
        return {"train": train, "held": held, "train_groups": len(train), "held_groups": len(held)}

    entries = []
    for n in range(3):
        held = sum(batches[n * 3:n * 3 + 3], [])
        outer = split(universe, held)
        train = outer["train"]
        # Каждой внутренней части достаются все страты целыми пакетами.
        inner = [split(train, sum([b for k, b in enumerate(batches)
                                  if k // 3 != n and k % 3 == j], [])) for j in range(3)]
        entries.append({"outer": outer, "inner": inner})
    definitions = {"rows": universe, "groups": groups, "outer_seed": 42, "inner_seed": 43,
                   "splitter": "StratifiedGroupKFold", "folds": entries}
    return chats, targets, groups, definitions


def test_saved_nested_splits_reproduce_and_reject_duplicates_or_outer_held():
    chats, targets, groups, definitions = synthetic_folds()
    folds = experiment.validated_folds(definitions, chats, groups, targets)
    assert folds == experiment.validated_folds(definitions, chats, groups, targets)
    assert len(folds) == 3 and sum(len(f.inner) for f in folds) == 9
    for f in folds:
        assert Counter(i for inner in f.inner for i in inner.held) == Counter(f.outer.train)
        assert not any(set(f.outer.held) & (set(i.train) | set(i.held)) for i in f.inner)
    definitions["folds"][0]["inner"][0]["train"][0] = folds[0].outer.held[0]
    with pytest.raises(ValueError, match="изоляция"):
        experiment.validated_folds(definitions, chats, groups, targets)


def test_outer_held_labels_and_tau_star_cannot_change_training_or_A():
    chats, targets, groups, definitions = synthetic_folds()
    fold = experiment.validated_folds(definitions, chats, groups, targets)[0]
    a = {i: chats[i] for i in fold.outer.train}
    h = {i: chats[i] for i in fold.outer.held}
    calls = []

    def scorer(fit, fit_targets, held):
        fit_ids = {c.row_index for c in fit}
        held_ids = {c.row_index for c in held}
        assert fit_ids == fit_targets.keys() and fit_ids <= a.keys()
        assert not fit_ids & held_ids and not any(hasattr(c, "target") for c in held)
        calls.append((fit_ids, held_ids))
        return {c.row_index: top2.rank(c, [0.9, 0.8]) for c in held}

    def run(all_targets, tau_star):
        return experiment.run_fold(fold, a, {i: all_targets[i] for i in a}, h,
                                   tau_star=tau_star, scorer=scorer, save_inner=lambda *_: None)

    internal, training, model, _, decisions = run(targets, 0.2)
    changed = targets | dict.fromkeys(h, "метка внешнего held")
    internal2, training2, model2, _, decisions2 = run(changed, 0.95)
    assert calls[:4] == [(set(s.train), set(s.held)) for s in (*fold.inner, fold.outer)]
    assert internal.keys() == internal2.keys() == a.keys()
    assert model is not None and model2 is not None
    assert training.fit_rows == training2.fit_rows
    assert training.threshold == training2.threshold
    assert np.array_equal(training.matrix, training2.matrix) and np.array_equal(model.coef_, model2.coef_)
    assert decisions["A"] == decisions2["A"] and decisions["B"] != decisions2["B"]
    with pytest.raises(ValueError, match="изолированы"):
        experiment.run_fold(fold, a, targets, h, tau_star=0.2, scorer=scorer, save_inner=lambda *_: None)


def test_real_best_encoders_fit_and_score_synthetic_rows():
    rows = [chat(i, "Могу заплатить 1000", (True, "Подумайте"), "Предлагаю 2000")
            for i in range(8)]
    targets = {c.row_index: "2000" for c in rows[:-1]}
    scorer = experiment.best_scores(rows[:-1], targets, rows[-1:])
    assert scorer.keys() == {7}
    assert scorer[7][0].candidate.text == "2000"
    assert 0 < scorer[7][1].score < scorer[7][0].score < 1
    no_candidate = chat(10, "Без чисел")
    assert experiment.best_scores(rows[:-1], targets, [no_candidate]) == {10: ()}


def test_single_class_keeps_best_even_when_both_occurrences_pass():
    rows = [chat(0, "1000", "2000")]
    rankings = {0: top2.rank(rows[0], [0.9, 0.8])}
    training = top2.prepare_training(rows, rankings, {0: "1000"})
    assert training.labels == (0,)
    assert top2.fit_reranker(training) is None
    result = top2.paired_decisions(rows, list(rankings.values()), None, training.threshold, 0.2)
    assert all(value[0].eligible and not value[0].swapped for value in result.values())


def test_metric_transitions_and_bootstrap_preserve_whole_chats_and_fold_sizes():
    rows = [chat(0, "1000", "2000", chat_id="group"), chat(1, "1000", "2000", chat_id="group"),
            chat(2, "1000", "2000"), chat(3, "1000", "2000"), chat(4, vertical="Goods")]
    membership = {0: 1, 1: 1, 2: 1, 3: 2, 4: 2}
    targets = {0: "2000", 1: "2000", 2: "1000", 3: "3000", 4: NONE}
    swapped = top2.Decision("1000", "2000", 0.5, True, True)
    hold = top2.Decision("1000", "1000", 0.9, False, False)
    none = top2.Decision(NONE, NONE, 0.5, False, False)
    decisions_a = {0: swapped, 1: swapped, 2: swapped, 3: swapped, 4: none}
    decisions_b = dict.fromkeys(range(4), hold) | {4: none}
    pooled = {"A": decisions_a, "B": decisions_b}
    rankings = {c.row_index: top2.rank(c, [0.8, 0.7] if c.row_index != 4 else []) for c in rows}
    counts = report.paired_metrics(rows, decisions_a, targets, rankings)
    assert counts["transitions"] == {"fixed": 2, "new_errors": 1, "swaps": 4, "wrong_to_wrong": 1, "issued": 4}
    assert counts["delta_f1_transport"] == 0.25
    assert counts["delta_macro_f1"] == 0.0625
    assert counts["best"]["verticals"]["Transport"]["C"] == 1
    assert counts["oracle"]["verticals"]["Transport"]["candidate_coverage"] == 0.75
    bounds = report.paired_bootstrap(rows, membership, targets, pooled, samples=250)
    assert bounds == report.paired_bootstrap(rows, membership, targets, pooled, samples=250)
    # Границы: удвоить регрессию из фолда 1 и выбрать пустой Goods во фолде 2,
    # либо удвоить группу с двумя исправлениями и выбрать тот же Goods.
    assert bounds["A"]["delta_f1_transport"] == [-1, 1]
    assert bounds["A"]["delta_macro_f1"] == [-0.25, 0.25]
    assert bounds["B"]["delta_f1_transport"] == [0, 0]
    with pytest.raises(ValueError, match="двух"):
        report.paired_bootstrap(rows, membership | {0: 2}, targets, pooled, samples=10)


def test_synthetic_run_writes_separate_outputs_before_evaluation(tmp_path, monkeypatch):
    chats, targets, groups, definitions = synthetic_folds()
    folds = experiment.validated_folds(definitions, chats, groups, targets)
    archived = {}
    settings = {"mode_B": {"threshold": 0.99}, "bootstrap": {"samples": 20, "seed": 42}, "inputs_sha256": {}}
    for i, c in chats.items():
        archived[i] = top2.rank(c, [0.9, 0.8])
    output = tmp_path / "synthetic_run"
    protected_file = tmp_path / "frozen_input.txt"
    protected_file.write_text("synthetic frozen input", encoding="utf-8")
    monkeypatch.setattr(experiment, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(experiment, "PROTECTED", (protected_file.name,))
    monkeypatch.setattr(experiment, "fit_and_score",
                        lambda split, *_: {i: archived[i] for i in split.held})
    original_metrics = experiment.metrics

    def after_predictions(*args):
        for mode in ("A", "B"):
            with gzip.open(output / f"predictions_{mode}.csv.gz", "rt", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                assert "target" not in reader.fieldnames and len(list(reader)) == len(chats)
        assert (output / "predictions_manifest.json").is_file()
        original_metrics(*args)

    monkeypatch.setattr(experiment, "metrics", after_predictions)
    experiment.run(output, settings, chats, targets, folds, archived, {"source": "synthetic"})
    assert len(list(output.glob("*inner*_scores.csv.gz"))) == 9
    assert len(list(output.glob("outer*_manifest.json"))) == 3
    for mode in ("A", "B"):
        result = json.loads((output / f"metrics_{mode}.json").read_text(encoding="utf-8"))
        assert result["mode"] == mode and len(result["folds"]) == 3
        assert ("decision" in result) == (mode == "A")
        with (output / f"transitions_{mode}.csv").open(encoding="utf-8") as stream:
            assert sum(int(row["chats"]) for row in csv.DictReader(stream) if row["outer_fold"] == "all") == len(chats)
