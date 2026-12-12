"""Однократная оценка замороженного Transport Top-2 на официальной validation."""

import argparse
import csv
import json
import re
import time
from collections import Counter
from math import isclose
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from avito_price_extraction import NONE, VERTICALS
from avito_price_extraction.data.dialogue_data import Row, group_rows, signature
from avito_price_extraction.evaluation.metrics import metric
from avito_price_extraction.models import inference
from avito_price_extraction.models import transport_top2 as top2
from avito_price_extraction.models import transport_top2_production as production
from avito_price_extraction.models import transport_top2_report as report
from avito_price_extraction.models import transport_top2_train as train
from avito_price_extraction.paths import DATA_DIR, PROJECT_ROOT


SOURCE = DATA_DIR / "val.csv"
HISTORICAL = production.STAGE / "validation.json"
HISTORICAL_SHA256 = "2c69c7a9e3439c08733dd8f2abdd063638e5086defc136e35de24967bb80fd83"
ROWS = 3621
BOOTSTRAP = {"samples": 10_000, "seed": 42}
CRITERIA = {
    "all_technical_checks_passed": True,
    "delta_f1_transport_strictly_greater_than": 0,
    "delta_f1_transport_ci95_lower_strictly_greater_than": 0,
    "fixed_strictly_greater_than_new_errors": True,
}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def freeze(model_dir):
    manifest_path = model_dir / "manifest.json"
    manifest = train.read_json(manifest_path)
    summary = model_dir / "training_summary.json"
    preflight = train.frozen_preflight()
    hashes = train.project_hashes(PROJECT_ROOT, {
        "data/val.csv": preflight["input_sha256"]["data/val.csv"],
        "data/train.csv": preflight["input_sha256"]["data/train.csv"],
        "artifacts/stage4/validation.json": HISTORICAL_SHA256,
        "artifacts/stage4/BEST.joblib": manifest["best"]["best_sha256"],
        "artifacts/stage4/frozen_config.json": manifest["best"]["frozen_config_sha256"],
        "answer.csv": manifest["input_sha256"]["answer.csv"],
    }) | train.project_hashes(model_dir, {
        "manifest.json": inference.digest(manifest_path), "reranker.joblib": manifest["model_sha256"],
        "training_summary.json": manifest["training_summary_sha256"], "fit_pairs.csv": manifest["fit_pairs_sha256"],
    })
    relevant = {"transport_top2_production.py", Path(__file__).name, "transport_top2_report.py"}
    code = manifest["training_code_sha256"] | manifest["feature_code_sha256"] | {
        name: checksum for name, checksum in train.prior.code_hashes().items() if Path(name).name in relevant
    }
    train.check_hashes(hashes | code)
    return {"experiment": 5, "model_run_id": manifest["run_id"], "evaluation_git_head": train.git_revision(),
            "validation_rows": ROWS, "cohort": manifest["preflight"], "thresholds": manifest["thresholds"],
            "bootstrap": {**BOOTSTRAP, "unit": "validation components by chat_id or normalized dialogue",
                          "method": "paired percentile", "quantiles": [.025, .975]},
            "acceptance": CRITERIA, "input_sha256": hashes, "code_sha256": code,
            "environment": train.prior.environment(), "threads": 1,
            "fit_score_distribution": train.read_json(summary)["fit_score_distribution"]}


def check_predictions(chats, baseline, batch):
    checks = Counter()
    pairs = []
    for i, (chat, price, decision) in enumerate(zip(chats, baseline, batch.decisions, strict=True)):
        candidates = chat.dialogue.candidates
        if decision.best != price or (price == NONE) != (decision.variant == NONE):
            raise ValueError("Обёртка изменила исходный ответ BEST или маску NONE")
        for prediction in (price, decision.variant):
            if prediction != NONE and not any(c.text == prediction and production.buyer_slice(chat, c)
                                              for c in candidates):
                raise ValueError("Ответ не является буквальным вхождением кандидата покупателя")
        vertical = chat.dialogue.vertical
        if vertical != top2.TRANSPORT:
            if decision.eligible or decision.swapped or decision.variant != price or i in batch.transport_rankings:
                raise ValueError("Изменился ответ или вызван переранжировщик другой вертикали")
            checks[vertical] += 1
            continue
        ranking = batch.transport_rankings[i]
        if (len(ranking) != len(candidates) or {item.position for item in ranking} != set(range(len(candidates)))
                or any(candidates[item.position] != item.candidate for item in ranking)):
            raise ValueError("Изменились вхождения кандидатов Transport")
        pair = top2.structural_pair(chat, ranking)
        allowed = top2.eligible(pair, decision.threshold)
        if decision.eligible != allowed or decision.swapped != (decision.variant != price):
            raise ValueError("Метка допуска или перестановки расходится с прогнозом")
        if decision.swapped and (not allowed or price != pair[0].candidate.text
                                 or decision.variant != pair[1].candidate.text):
            raise ValueError("Цена замены выходит за пределы допустимой пары Transport")
        if allowed:
            pairs.append(pair)
    return dict(checks), pairs


def save_predictions(directory, model_dir, frozen):
    legacy = inference.load_frozen(production.STAGE, "BEST")
    ids, dialogues = inference.read_dialogues(SOURCE)
    tops = inference.top_scores(dialogues, legacy)
    baseline = inference.answers(dialogues, tops, legacy["thresholds"])

    wrapper = production.TransportTop2Inference.load(transport_top2_enabled=True, artifact_dir=model_dir,
                                                      require_reranker=True)
    chats = production.read_chats(SOURCE)
    if (len(ids) != ROWS or ids != [chat.chat_id for chat in chats]
            or dialogues != [chat.dialogue for chat in chats]):
        raise ValueError("Пути inference расходятся по строкам или кандидатам")
    batch = wrapper.predict(chats)
    if batch.status.mode != "enabled" or list(batch.tops) != tops:
        raise ValueError("Требуются активный Transport Top-2 и исходные top-1/scores BEST")
    variant = [decision.variant for decision in batch.decisions]
    other_verticals, pairs = check_predictions(chats, baseline, batch)
    predictions = {"best.csv": baseline, "best_transport_top2.csv": variant}
    for name, answers in predictions.items():
        inference.write_predictions(directory / name, ids, answers)
    sha256 = {name: inference.digest(directory / name) for name in predictions}
    issue = {"rows": len(ids), "freeze_sha256": inference.digest(directory / "frozen_evaluation.json"),
             "prediction_sha256": sha256, "inference_status": batch.status.mode, "checks": {
                 "unique_ids_and_original_order": True, "same_candidates_and_legacy_tops": True,
                 "literal_buyer_candidate": True, "none_mask_equal": True, "top2_swaps_only": True,
                 "unchanged_other_vertical_rows": other_verticals, "active_model_without_fallback": True,
             }}
    train.check_hashes(frozen["input_sha256"] | frozen["code_sha256"])
    write_json(directory / "prediction_manifest.json", issue)
    return chats, batch, pairs, issue


def read_predictions(path, ids):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise ValueError("Некорректный формат сохранённых прогнозов")
        rows = list(reader)
    if [row["chat_id"] for row in rows] != ids or any(None in row or not row["target_price"] for row in rows):
        raise ValueError("Некорректный набор строк в сохранённых прогнозах")
    return {row["chat_id"]: row["target_price"] for row in rows}


def load_scoring_inputs(directory, chats, frozen, issue):
    if (train.read_json(directory / "prediction_manifest.json") != issue
            or inference.digest(directory / "frozen_evaluation.json") != issue["freeze_sha256"]
            or train.read_json(directory / "frozen_evaluation.json") != frozen
            or set(issue["prediction_sha256"]) != {"best.csv", "best_transport_top2.csv"}):
        raise ValueError("Требуются сохранённые прогнозы обеих систем и замороженный протокол")
    ids = [chat.chat_id for chat in chats]
    predictions = {}
    for name, sha256 in issue["prediction_sha256"].items():
        path = directory / name
        if inference.digest(path) != sha256:
            raise ValueError("Контрольная сумма сохранённого прогноза расходится")
        predictions[name] = read_predictions(path, ids)
    train.check_hashes(frozen["input_sha256"] | frozen["code_sha256"])

    # Первая точка доступа к значениям target в Experiment 5.
    labels = {}
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        for row, chat in zip(csv.DictReader(stream, strict=True), chats, strict=True):
            if row["chat_id"] != chat.chat_id or row["vertical"] != chat.dialogue.vertical or not row["target"].strip():
                raise ValueError("Целевые значения validation не соответствуют входным строкам")
            labels[row["chat_id"]] = (row["vertical"], row["target"])
    return labels, predictions["best.csv"], predictions["best_transport_top2.csv"]


def paired_bootstrap(chats, labels, best, variant, *, samples, seed):
    groups = group_rows([Row(i, chat.chat_id, chat.dialogue.vertical, None, None,
                             signature(chat.messages) if chat.messages else None)
                         for i, chat in enumerate(chats)])
    totals = np.zeros((len(groups), len(VERTICALS), 2), dtype=np.int64)
    for i, group in enumerate(groups):
        for row in group:
            vertical, target = labels[row.chat_id]
            a, b = best[row.chat_id], variant[row.chat_id]
            if (a == NONE) != (b == NONE):
                raise ValueError("Для парного bootstrap маски NONE должны совпадать")
            v = VERTICALS.index(vertical)
            totals[i, v, 0] += int(target != NONE) + int(a != NONE)
            totals[i, v, 1] += int(target != NONE and b == target) - int(target != NONE and a == target)
    rng = np.random.default_rng(seed)
    deltas = np.empty((samples, len(VERTICALS)), dtype=np.float64)
    rows = len(groups)
    flat = totals.reshape(rows, -1)
    # При общей маске 2 × ΔC / (P + T) равна разности официальных F1.
    for i in range(samples):
        multiplicities = np.bincount(rng.integers(rows, size=rows), minlength=rows)
        denominator, delta_c = (multiplicities @ flat).reshape(-1, 2).T
        deltas[i] = np.divide(2 * delta_c, denominator, out=np.zeros(len(VERTICALS)), where=denominator != 0)
    return {"samples": samples, "seed": seed, "components": rows,
            "non_singleton_components": sum(len(group) > 1 for group in groups),
            "delta_f1_transport": np.quantile(deltas[:, VERTICALS.index(top2.TRANSPORT)], [.025, .975]).tolist(),
            "delta_macro_f1": np.quantile(deltas.mean(axis=1), [.025, .975]).tolist()}


def evaluate(chats, batch, pairs, labels, best, variant, frozen):
    reference = metric(labels, best)
    if reference != train.read_json(HISTORICAL)["models"]["BEST"]["metrics"]:
        raise ValueError("BEST не воспроизвела исторические P/T/C и метрики Stage 4.2")
    result = metric(labels, variant)
    oracle = {}
    for chat in chats:
        _, target = labels[chat.chat_id]
        oracle[chat.chat_id] = (target if target != NONE and any(c.text == target for c in chat.dialogue.candidates)
                               else NONE)
    ceiling = metric(labels, oracle)
    tallies = ceiling["verticals"]
    coverage = {v: tally["C"] / tally["T"] if tally["T"] else None for v, tally in tallies.items()}
    coverage["all"] = sum(tally["C"] for tally in tallies.values()) / sum(tally["T"] for tally in tallies.values())
    targets = {chat_id: target for chat_id, (_, target) in labels.items()}
    decisions = dict(zip(labels, batch.decisions, strict=True))
    changes = {v: report.transitions([cid for cid, (vertical, _) in labels.items() if vertical == v],
                                     decisions, targets) for v in VERTICALS}
    for v in VERTICALS:
        a, b = reference["verticals"][v], result["verticals"][v]
        if (a["P"] != b["P"] or a["T"] != b["T"] or b["C"] - a["C"] != changes[v]["fixed"] - changes[v]["new_errors"]
                or (v != top2.TRANSPORT and a != b)):
            raise ValueError("Маска выдачи или парная декомпозиция метрик нарушена")
    delta_f1 = result["verticals"][top2.TRANSPORT]["f1"] - reference["verticals"][top2.TRANSPORT]["f1"]
    delta_macro = result["macro_f1"] - reference["macro_f1"]
    if not isclose(delta_macro, delta_f1 / 4, abs_tol=1e-14):
        raise ValueError("Дельта Macro-F1 расходится с дельтой Transport/4")
    interval = paired_bootstrap(chats, labels, best, variant, **BOOTSTRAP)
    low, high = (frozen["fit_score_distribution"]["second_score"][name] for name in ("min", "max"))
    s1 = [a.score for a, _ in pairs]
    s2 = [b.score for _, b in pairs]
    transport = changes[top2.TRANSPORT]
    conditions = {"all_technical_checks_passed": True,
                  "positive_transport_delta": delta_f1 > CRITERIA["delta_f1_transport_strictly_greater_than"],
                  "positive_transport_ci_lower": interval["delta_f1_transport"][0]
                  > CRITERIA["delta_f1_transport_ci95_lower_strictly_greater_than"],
                  "more_fixes_than_new_errors": transport["fixed"] > transport["new_errors"]}
    return {"best": reference, "variant": result, "delta_f1_transport": delta_f1, "delta_macro_f1": delta_macro,
            "oracle": ceiling, "candidate_coverage": coverage, "transitions_by_vertical": changes,
            "transport_eligibility": {"eligible": len(pairs), "fit_second_score_range": [low, high],
                                      "below_fit_range": sum(value < low for value in s2),
                                      "above_fit_range": sum(value > high for value in s2),
                                      "inside_fit_range": sum(low <= value <= high for value in s2),
                                      "first_score": train.distribution(s1), "second_score": train.distribution(s2),
                                      "score_gap": train.distribution([a - b for a, b in zip(s1, s2, strict=True)])},
            "bootstrap_95": interval, "acceptance": {"accepted": all(conditions.values()), "conditions": conditions}}


def run(model_id, run_id):
    started = time.perf_counter()
    model_dir = train.OUTPUT / model_id
    directory = model_dir / "validation" / run_id
    frozen = freeze(model_dir)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "frozen_evaluation.json", frozen)
    with threadpool_limits(limits=1):
        chats, batch, pairs, issue = save_predictions(directory, model_dir, frozen)
        labels, best, variant = load_scoring_inputs(directory, chats, frozen, issue)
        metrics = evaluate(chats, batch, pairs, labels, best, variant, frozen)
    train.check_hashes(frozen["input_sha256"] | frozen["code_sha256"])
    metrics.update({"model_run_id": model_id, "validation_run_id": run_id, "rows": len(labels),
                    "technical_checks": issue["checks"], "wall_seconds": time.perf_counter() - started,
                    "prediction_manifest_sha256": inference.digest(directory / "prediction_manifest.json")})
    write_json(directory / "metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-run", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value) for value in (args.model_run, args.run_id)):
        parser.error("Ожидались имена каталогов версий")
    print(json.dumps(run(args.model_run, args.run_id), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
