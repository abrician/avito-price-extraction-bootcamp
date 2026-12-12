import json
from dataclasses import replace
from importlib.metadata import version
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from avito_price_extraction import NONE, VERTICALS
from avito_price_extraction.evaluation.metrics import metric
from avito_price_extraction.models import inference
from avito_price_extraction.models import transport_top2 as top2
from avito_price_extraction.models import transport_top2_artifact as artifact
from avito_price_extraction.models import transport_top2_production as production
from avito_price_extraction.models import transport_top2_train as fit
from avito_price_extraction.models import transport_top2_validation as validation
from test_transport_top2_experiment import chat


class ScoreModel:
    def __init__(self, scores):
        self.scores = np.array(scores, dtype=np.float64)
        self.calls = 0

    def predict_proba(self, matrix):
        self.calls += 1
        return np.column_stack((1 - self.scores, self.scores))


@pytest.fixture
def best(monkeypatch):
    monkeypatch.setattr(production.features, "transform_blocks", lambda dialogues, encoders: {})
    monkeypatch.setattr(production.features, "combine_blocks", lambda blocks, names: None)

    def make(scores):
        return {"classifier": ScoreModel(scores), "encoders": {}, "blocks": ("words",),
                "thresholds": dict.fromkeys(VERTICALS, artifact.TAU_STAR)}

    return make


def fit_sample():
    chats = [chat(0, "1 000 руб", (True, "Договорились"), "1 500 руб"),
             chat(1, "1 000", (True, "Нет"), (True, "Предлагаю 2 000"), "Согласен, 2 000"),
             chat(2, "3000", "5000")]
    named_scores = [{"1 000 руб": .9, "1 500 руб": .8}, {"1 000": .9, "2 000": .81},
                    {"3000": .3, "5000": .2}]
    scores = [[named.get(c.text, .05) for c in row.dialogue.candidates]
              for named, row in zip(named_scores, chats, strict=True)]
    ranks = {c.row_index: top2.rank(c, s) for c, s in zip(chats, scores, strict=True)}
    targets = {0: "1 000 руб", 1: "2 000", 2: NONE}
    return chats, scores, ranks, targets


def test_fit_reproducibility_and_exact_runtime_feature_matrix(best, tmp_path):
    chats, scores, ranks, targets = fit_sample()
    with threadpool_limits(limits=1):
        first = top2.prepare_training(chats, ranks, targets)
        repeated = top2.prepare_training(chats, ranks, targets)
        assert first.threshold == repeated.threshold == pytest.approx((.9 + .3) / 2)
        assert first.fit_rows == repeated.fit_rows == (0, 1)
        assert first.labels == repeated.labels == (0, 1)
        assert first.matrix.dtype == repeated.matrix.dtype == np.float64
        assert first.matrix.shape == (2, 14)
        assert artifact.feature_contract()["names"] == list(top2.FEATURE_NAMES) == [
            "score_gap", "second_score", "turn_direction", "turn_distance", "later_lower", "later_higher",
            "later_equal", "later_unknown", "repeat_delta", "seller_quote_agreement_delta", "offer_delta",
            "excluded_delta", "seller_acceptance_delta", "seller_refusal_delta",
        ]
        np.testing.assert_array_equal(first.matrix, repeated.matrix)
        model = top2.fit_reranker(first)
        fit.compare_estimators(model, top2.fit_reranker(repeated), first.matrix)
    binding = {"best_sha256": "synthetic", "thresholds": dict.fromkeys(VERTICALS, artifact.TAU_STAR)}
    save_artifact(tmp_path, model, binding, tau_fit=first.threshold)
    loaded = artifact.load_reranker(tmp_path, binding)

    def capture(matrix):
        np.testing.assert_array_equal(matrix, first.matrix)
        np.testing.assert_array_equal(loaded.predict_proba(matrix), model.predict_proba(first.matrix))
        return loaded.predict_proba(matrix)

    first_stage = best([value for row in scores[:2] for value in row])
    wrapper = production.TransportTop2Inference(first_stage, SimpleNamespace(predict_proba=capture),
                                                production.Status("enabled"))
    batch = wrapper.predict(chats[:2])
    assert first_stage["classifier"].calls == 1
    assert all(r.eligible for r in batch.decisions)
    assert batch.tops == tuple(inference.top_scores([c.dialogue for c in chats[:2]], first_stage))


def save_artifact(folder, model, binding, *, tau_fit=.6):
    joblib.dump(model, folder / "reranker.joblib", compress=3)
    manifest = {
        "best": binding, "environment": {"scikit-learn": version("scikit-learn")},
        "thresholds": artifact.thresholds(tau_fit), "feature_contract": artifact.feature_contract(),
        "training_parameters": {**artifact.LR_PARAMS, "regularization": "L2"},
        "feature_code_sha256": artifact.feature_code_hashes(),
        "model_sha256": inference.digest(folder / "reranker.joblib"),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


@pytest.mark.parametrize("corruption", ["schema", "best", "code", "threshold", "checksum", "joblib", "classes"])
def test_invalid_artifact_fails_safely(corruption, best, monkeypatch, tmp_path):
    chats, scores, ranks, targets = fit_sample()
    model = top2.fit_reranker(top2.prepare_training(chats, ranks, targets))
    binding = {"best_sha256": "synthetic", "thresholds": dict.fromkeys(VERTICALS, artifact.TAU_STAR)}
    if corruption == "classes":
        model.classes_ = np.array([1, 0])
    manifest = save_artifact(tmp_path, model, binding)
    if corruption == "schema":
        manifest["feature_contract"]["names"].reverse()
    if corruption == "best":
        manifest["best"] = {**binding, "best_sha256": "different"}
    if corruption == "code":
        manifest["feature_code_sha256"] = {}
    if corruption == "threshold":
        manifest["thresholds"]["candidate_comparison"] = ">="
    if corruption in ("checksum", "joblib"):
        (tmp_path / "reranker.joblib").write_bytes(b"corrupt")
        if corruption == "joblib":
            manifest["model_sha256"] = inference.digest(tmp_path / "reranker.joblib")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    calls = []
    load = joblib.load

    def track(file):
        calls.append(True)
        return load(file)

    monkeypatch.setattr(joblib, "load", track)
    monkeypatch.setattr(inference, "load_frozen", lambda *args: best(scores[0]))
    monkeypatch.setattr(artifact, "best_binding", lambda *args: binding)
    with pytest.raises(artifact.ArtifactError):
        production.TransportTop2Inference.load(transport_top2_enabled=True, artifact_dir=tmp_path,
                                               require_reranker=True)
    fallback = production.TransportTop2Inference.load(transport_top2_enabled=True, artifact_dir=tmp_path)
    batch = fallback.predict(chats[:1])
    assert batch.status.mode == "fallback" and batch.status.reason
    assert batch.decisions[0].variant == batch.decisions[0].best == "1 000 руб"
    assert len(calls) == (2 if corruption in ("joblib", "classes") else 0)


def test_disabled_and_missing_artifact_use_legacy_best(best, monkeypatch, tmp_path):
    row = chat(0, "1000", "2000")
    model = best([.7, .8])
    monkeypatch.setattr(inference, "load_frozen", lambda *args: model)
    legacy = inference.top_scores
    legacy_calls, load_calls = [], []

    def capture(dialogues, loaded):
        legacy_calls.append(loaded)
        return legacy(dialogues, loaded)

    def binding(stage):
        load_calls.append(stage)
        return {"thresholds": model["thresholds"]}

    monkeypatch.setattr(inference, "top_scores", capture)
    monkeypatch.setattr(artifact, "best_binding", binding)
    disabled = production.TransportTop2Inference.load(artifact_dir=tmp_path / "missing").predict([row])
    assert disabled.status.mode == "disabled" and not load_calls
    fallback = production.TransportTop2Inference.load(transport_top2_enabled=True,
                                                    artifact_dir=tmp_path / "missing").predict([row])
    assert fallback.status.mode == "fallback" and len(load_calls) == 1
    assert legacy_calls == [model, model]
    assert fallback.decisions == disabled.decisions
    assert fallback.decisions[0].variant == "2000"
    with pytest.raises(artifact.ArtifactError):
        production.TransportTop2Inference.load(require_reranker=True)


@pytest.mark.parametrize("probability", [.5, np.nextafter(.5, 1)])
def test_strict_thresholds_stable_ties_and_none_mask(best, probability):
    tau = artifact.TAU_STAR
    rows = [chat(0), chat(1, "1000"), chat(2, "1000", "2000"), chat(3, "1000", "2000"),
            chat(4, "1 000", "2\u202f000"), chat(5, "1000", "1000", "3000"),
            chat(6, "1000 или 2000", "3000")]
    rows += [chat(7 + k, "1000", "2000", vertical=v) for k, v in enumerate(VERTICALS) if v != top2.TRANSPORT]
    scores = [tau, .9, tau, tau, tau, .8, .8, .9, .85, .8, .9, .85, .8] + [.9, .8] * 3
    model = best(scores)
    wrapper = production.TransportTop2Inference(model, ScoreModel([probability]), production.Status("enabled"))
    batch = wrapper.predict(rows)
    assert model["classifier"].calls == 1
    assert [r.best for r in batch.decisions] == [NONE, NONE, "1000", NONE, "1 000", "1000", "1000"] + ["1000"] * 3
    assert [i for i, decision in enumerate(batch.decisions) if decision.eligible] == [4]
    swapped = probability > .5
    assert [i for i, decision in enumerate(batch.decisions) if decision.swapped] == ([4] if swapped else [])
    assert batch.decisions[4].variant == ("2\u202f000" if swapped else "1 000")
    assert all((r.best == NONE) == (r.variant == NONE) for r in batch.decisions)
    assert batch.transport_rankings[4][0].position == 0
    assert all(r.best == r.variant for r in batch.decisions[7:])


def test_empty_batches_never_call_classifiers(best):
    model, reranker = best([]), ScoreModel([])
    wrapper = production.TransportTop2Inference(model, reranker, production.Status("enabled"))
    assert wrapper.predict([]).decisions == ()
    assert wrapper.predict([chat(0, "Здравствуйте")]).decisions[0].variant == NONE
    assert model["classifier"].calls == reranker.calls == 0


@pytest.mark.parametrize("invalid", ["role", "bounds"])
def test_replacement_must_be_a_literal_buyer_slice(invalid, best):
    row = chat(0, "1000", (True, "2000"), "2000")
    first, second = row.dialogue.candidates
    second = replace(second, message_index=1) if invalid == "role" else replace(second, end=50)
    row = replace(row, dialogue=replace(row.dialogue, candidates=(first, second)))
    wrapper = production.TransportTop2Inference(best([.9, .8]), ScoreModel([.99]), production.Status("enabled"))
    with pytest.raises(ValueError, match="буквальность"):
        wrapper.predict([row])


def test_official_scoring_requires_both_saved_prediction_hashes(tmp_path, monkeypatch):
    class UnavailableTargets:
        def open(self, **kwargs):
            pytest.fail("Validation target requested before checking prediction SHA-256")

    monkeypatch.setattr(validation, "SOURCE", UnavailableTargets())
    chats = [chat(0, "1000", chat_id="007")]
    frozen = {"input_sha256": {}, "code_sha256": {}}
    frozen_path = tmp_path / "frozen_evaluation.json"
    validation.write_json(frozen_path, frozen)
    paths = [tmp_path / name for name in ("best.csv", "best_transport_top2.csv")]
    for path in paths:
        inference.write_predictions(path, ["007"], ["1000"])
    issue = {"freeze_sha256": inference.digest(frozen_path),
             "prediction_sha256": {path.name: inference.digest(path) for path in paths}}
    validation.write_json(tmp_path / "prediction_manifest.json", issue)
    paths[1].write_text("chat_id,target_price\n007,2000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        validation.load_scoring_inputs(tmp_path, chats, frozen, issue)


def test_grouped_bootstrap_matches_recomputing_official_f1():
    chats = [chat(0, "1000 руб"), chat(1, "１０００ РУБ"), chat(2, "3000"),
             chat(3, "4000", vertical="Goods")]
    labels = {row.chat_id: (row.dialogue.vertical, p)
              for row, p in zip(chats, ["1000", "1000", "3000", "4000"], strict=True)}
    ids = list(labels)
    first = dict(zip(ids, ["2000", "2000", "3000", "4000"], strict=True))
    second = dict(zip(ids, ["1000", "1000", "1500", "4000"], strict=True))
    samples, seed = 120, 42
    got = validation.paired_bootstrap(chats, labels, first, second, samples=samples, seed=seed)
    groups = [ids[:2], ids[2:3], ids[3:]]
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(samples):
        sample = [cid for index in rng.integers(3, size=3) for cid in groups[index]]
        a = metric(dict(enumerate(labels[cid] for cid in sample)), dict(enumerate(first[cid] for cid in sample)))
        b = metric(dict(enumerate(labels[cid] for cid in sample)), dict(enumerate(second[cid] for cid in sample)))
        deltas.append((b["verticals"]["Transport"]["f1"] - a["verticals"]["Transport"]["f1"],
                       b["macro_f1"] - a["macro_f1"]))
    assert got["components"] == 3 and got["non_singleton_components"] == 1
    np.testing.assert_allclose([got["delta_f1_transport"], got["delta_macro_f1"]],
                               np.quantile(deltas, [.025, .975], axis=0).T, rtol=0, atol=1e-14)
