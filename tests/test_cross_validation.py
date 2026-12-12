from collections import defaultdict
from dataclasses import replace

import numpy as np

from avito_price_extraction import NONE
from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.models import cross_validation as cv, model_experiments as experiments
from avito_price_extraction.models.inference import answers


def dialogue(*messages, vertical="Goods"):
    return features.Dialogue.from_messages(messages, vertical)


def test_folds_keep_linked_dialogues_and_hold_out_every_row_once():
    strata = np.repeat(np.arange(8), 12)
    groups = np.repeat(np.arange(48), 2)
    indices = np.arange(len(groups))
    splits = cv.folds(indices, strata, groups, 42)
    assert sorted(i for _, held in splits for i in held) == indices.tolist()
    for train, held in splits:
        assert not set(groups[train]) & set(groups[held])
        assert len(set(strata[held])) == 8
        inner = cv.folds(train, strata, groups, 43)
        assert all(not set(groups[held]) & set(groups[i]) for fold in inner for i in fold)


def test_cross_message_features_keep_candidate_order_and_require_comparable_currency():
    chat = dialogue((False, "За 1200 руб заберу"), (True, "За 1300 руб отдам"),
                    (False, "Могу 1500 руб, доставка 200 руб"), (False, "За 1600 usd куплю"))
    by_message = defaultdict(dict)
    for c, row in zip(chat.candidates, features.cross_message_rows([chat]), strict=True):
        by_message[c.message_index][c.text] = row
    assert by_message[0]["1200 руб"].split() == ["prev_missing", "next_less_1_1"]
    assert by_message[2]["1500 руб"].split() == ["prev_greater_1_1", "next_unknown_1_1"]
    assert by_message[3]["1600 usd"].startswith("prev_unknown_1_0")
    assert not by_message[1]


def test_ambiguous_scales_and_payment_rates_are_excluded_from_comparison():
    chat = dialogue((False, "Могу 12"), (False, "Могу 1200 руб в месяц"))
    assert all(features.explicit_amount(c) is None for c in chat.candidates)


def test_threshold_does_not_change_top_candidate_or_accept_equal_score():
    chat = dialogue((False, "Могу за 12,5к"))
    hit = next(c for c in chat.candidates if c.text == "12,5к")
    assert answers([chat], [(hit, 0.4)], {"Goods": 0.4}) == [NONE]
    assert answers([chat], [(hit, 0.41)], {"Goods": 0.4}) == ["12,5к"]
    assert answers([chat], [(None, 0.0)], {"Goods": 0.0}) == [NONE]


def test_threshold_shrinks_toward_global_and_uses_global_for_rare_vertical():
    goods = dialogue((False, "Могу 1200 руб"))
    realty = replace(goods, vertical="Realty")
    services = replace(goods, vertical="Services")
    hit = next(c for c in goods.candidates if c.text == "1200 руб")
    dls = [goods] * 100 + [realty] * 100 + [services]
    scores = ([(hit, 0.9)] * 50 + [(hit, 0.8)] * 50 +
              [(hit, 0.6)] * 50 + [(hit, 0.3)] * 50 + [(hit, 0.1)])
    targets = ([hit.text] * 50 + [NONE] * 50) * 2 + [hit.text]
    part = experiments.LabeledPart(dls, targets, [])
    common = cv.fit_thresholds(part, scores)["Goods"]
    shrunk = cv.fit_thresholds(part, scores, shrink=True)
    assert shrunk["Services"] == common == shrunk["Transport"]
    assert np.isclose(shrunk["Goods"], (common + 0.85) / 2)
    assert np.isclose(shrunk["Realty"], (common + 0.45) / 2)


def test_fold_vectorizer_learns_vocabulary_only_from_training_rows():
    train = dialogue((False, "Могу 1200 руб"))
    held = dialogue((False, "Эксклюзивно 1300 руб"))
    fit = experiments.LabeledPart([train, train], [], [])
    holdout = experiments.LabeledPart([held, held], [], [])
    matrices, encoders = cv.fit_blocks(fit, holdout, ("words",))
    assert "могу" in encoders["words"].vocabulary_
    assert "эксклюзивно" not in encoders["words"].vocabulary_
    assert matrices["words"][1].shape == (2 * len(held.candidates), matrices["words"][0].shape[1])
