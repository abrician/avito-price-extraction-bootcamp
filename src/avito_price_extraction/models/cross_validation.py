"""Групповая кросс-валидация, калибровка порогов и заморозка финалистов."""

import argparse
import gzip
import json
import platform
import shutil
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import psutil
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from avito_price_extraction import NONE, SEED, VERTICALS
from avito_price_extraction.data import dialogue_data
from avito_price_extraction.extraction import candidate_generator as generator
from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.models import model_experiments as experiments
from avito_price_extraction.models.inference import answers, digest, load_frozen, predict_csv, top_scores
from avito_price_extraction.paths import ARTIFACTS_DIR, DATA_DIR


OUTPUT = ARTIFACTS_DIR / "stage4"
NAMES = ("SIMPLE", "E4", "BEST", "E4_balanced")
BRANCHES = ("vertical_thresholds", "cross_message")
BLOCK = "cross_message"
SHRINKAGE = 0.5
MIN_PRICES = 50
BOOTSTRAPS = 1000


def read_train():
    manifest_path = ARTIFACTS_DIR / "stage1/train_split.json"
    manifest = experiments.read_json(manifest_path)
    parts, integrity = experiments.read_fit_dev(DATA_DIR, ARTIFACTS_DIR / "stage2", manifest_path)
    rows, _ = dialogue_data.read_split(DATA_DIR, "train")
    group_by_row = {row.index: group[0].index for group in dialogue_data.group_rows(rows) for row in group}
    records = {}
    for name, part in parts.items():
        # Экспорт сохраняет свой порядок. Для объединения частей нужен индекс строки train.
        with gzip.open(ARTIFACTS_DIR / "stage2" / f"{name}_features.jsonl.gz", "rt", encoding="utf-8") as stream:
            order = [json.loads(line)["row_index"] for line in stream]
        for index, dialogue, target in zip(order, part.dialogues, part.targets, strict=True):
            records[index] = (dialogue, target)
    indices = sorted(records)
    if set(indices) != set(manifest["fit"]) | set(manifest["dev"]):
        raise ValueError("Разбиение и набор подготовленных диалогов расходятся")
    dialogues, targets = map(list, zip(*(records[index] for index in indices), strict=True))
    return (experiments.LabeledPart(dialogues, targets, []), np.array(indices),
            np.array([group_by_row[i] for i in indices]), integrity)


def subset(part, indices):
    return experiments.LabeledPart([part.dialogues[i] for i in indices], [part.targets[i] for i in indices], [])


def candidate_labels(part):
    return [label for dl, target in zip(part.dialogues, part.targets, strict=True)
            for label in generator.candidate_labels(dl.candidates, target)]


def folds(indices, strata, groups, seed):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    result = []
    for train, held in splitter.split(indices, strata[indices], groups[indices]):
        a, b = indices[train], indices[held]
        if np.intersect1d(groups[a], groups[b]).size or len(set(strata[b])) != 8:
            raise ValueError("Нарушена целостность групп или отсутствует страта")
        result.append((a, b))
    if not np.array_equal(np.sort(np.concatenate([b for _, b in result])), indices):
        raise ValueError("OOF должен покрывать каждую строку ровно один раз")
    return result


@dataclass
class Split:
    train: np.ndarray
    held: np.ndarray
    matrices: dict
    scores: dict
    timings: dict


def fit_blocks(train, held, blocks):
    matrices, encoders = {}, {}
    for name in blocks:
        vectorizer = features.make_encoder(name)
        fit = vectorizer.fit_transform(features.feature_rows(train.dialogues, name)).tocsr()
        check = vectorizer.transform(features.feature_rows(held.dialogues, name)).tocsr() if held is not None else None
        matrices[name] = fit, check
        encoders[name] = vectorizer
    return matrices, encoders


def matrix(blocks, names, side):
    return features.combine_blocks({name: blocks[name][side] for name in names}, names)


def fit_lr(config, feature_matrix, labels):
    model = LogisticRegression(solver="liblinear", max_iter=experiments.MAX_ITER,
                               random_state=SEED, C=config.C,
                               class_weight=config.class_weight)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.linear_model")
        return model.fit(feature_matrix, labels)


def score_split(part, run, configs, add_blocks):
    train, held = subset(part, run.train), subset(part, run.held)
    now = time.perf_counter()
    new, _ = fit_blocks(train, held, add_blocks)
    run.matrices.update(new)
    run.timings["+".join(add_blocks)] = time.perf_counter() - now
    labels = candidate_labels(train)
    combined = {}
    for alias, config in configs.items():
        if config.blocks not in combined:
            combined[config.blocks] = tuple(matrix(run.matrices, config.blocks, side) for side in (0, 1))
        fit, check = combined[config.blocks]
        now = time.perf_counter()
        model = fit_lr(config, fit, labels)
        fit_seconds = time.perf_counter() - now
        now = time.perf_counter()
        probabilities = model.predict_proba(check)[:, 1]
        run.scores[alias] = features.top_candidates(held.dialogues, probabilities)
        run.timings[alias] = {"fit_seconds": fit_seconds,
                              "predict_seconds": time.perf_counter() - now,
                              "iterations": int(model.n_iter_[0])}


def pooled(indices, runs, alias):
    rows = {int(i): item for run in runs for i, item in zip(run.held, run.scores[alias], strict=True)}
    if len(rows) != len(indices) or sum(len(run.held) for run in runs) != len(indices):
        raise ValueError("Неверное объединение OOF")
    return [rows[int(i)] for i in indices]


def fit_thresholds(part, scores, shrink=False):
    threshold = experiments.tune_threshold(part, scores)
    thresholds = dict.fromkeys(VERTICALS, threshold)
    if shrink:
        for vertical in VERTICALS:
            indices = [i for i, dl in enumerate(part.dialogues) if dl.vertical == vertical]
            local = subset(part, indices)
            tops = [scores[i] for i in indices]
            if (sum(target != NONE for target in local.targets) >= MIN_PRICES and
                    any(c is not None and c.text == target for (c, _), target
                        in zip(tops, local.targets, strict=True))):
                thresholds[vertical] += SHRINKAGE * (experiments.tune_threshold(local, tops) - threshold)
    return thresholds


def diagnostics(part, scores, thresholds):
    output = answers(part.dialogues, scores, thresholds)
    errors = {v: Counter() for v in VERTICALS}
    for dl, target, (top, score), predicted in zip(part.dialogues, part.targets, scores, output, strict=True):
        counts = errors[dl.vertical]
        hits = [c for c in dl.candidates if target != NONE and c.text == target]
        if hits:
            counts["covered"] += 1
            if top.text == target:
                counts["correct_top"] += 1
            elif any(c.message_index == top.message_index for c in hits):
                counts["same_message_wrong_top"] += 1
            else:
                counts["cross_message_wrong_top"] += 1
        if top is not None:
            counts["has_candidates"] += 1
        if target == NONE:
            kind = "correct_none" if predicted == NONE else "false_price"
        elif predicted == target:
            kind = "exact_price"
        elif predicted == NONE:
            kind = ("abstained_no_candidates" if top is None else "abstained_uncovered" if not hits
                    else "abstained_correct_top" if top.text == target else "abstained_wrong_top")
        else:
            kind = "wrong_boundary" if experiments.related_boundaries(top, target) else "wrong_candidate"
            kind += "_covered" if hits else "_uncovered"
        counts[kind] += 1
    return output, {"metrics": experiments.official_metric(part, output), "errors": errors,
                    "thresholds": thresholds}


def compare(part, groups, fold_ids, control, variant):
    """Парный бутстрэп компонент при фиксированных прогнозах."""
    control, variant, truth = map(np.asarray, (control, variant, part.targets))
    verticals = np.array([dl.vertical for dl in part.dialogues])
    rng = np.random.default_rng(SEED)
    samples = np.zeros(BOOTSTRAPS)
    for vertical in VERTICALS:
        mask = verticals == vertical
        t, a, b = truth[mask], control[mask], variant[mask]
        _, group_index = np.unique(groups[mask], return_inverse=True)
        if not len(t):
            continue
        tallies = np.column_stack([np.bincount(group_index, weights=stat) for stat in
                                  (t != NONE, a != NONE, (a == t) & (t != NONE),
                                   b != NONE, (b == t) & (t != NONE))])
        for i in range(BOOTSTRAPS):
            drawn = rng.integers(len(tallies), size=len(tallies))
            g, p1, c1, p2, c2 = tallies[drawn].sum(axis=0)
            samples[i] += ((2*c2/(g+p2) if g+p2 else 0) - (2*c1/(g+p1) if g+p1 else 0)) / 4
    deltas = []
    for fold_id in np.unique(fold_ids):
        i = np.flatnonzero(fold_ids == fold_id)
        split = subset(part, i)
        deltas.append(experiments.official_metric(split, variant[i])["macro_f1"] -
                      experiments.official_metric(split, control[i])["macro_f1"])
    delta = experiments.official_metric(part, variant)["macro_f1"] - experiments.official_metric(part, control)["macro_f1"]
    ci = np.quantile(samples, [0.025, 0.975]).tolist()
    return {"delta": delta, "fold_deltas": deltas, "ci95": ci,
            "passes": bool(delta > 0 and sum(d > 0 for d in deltas) >= 2 and ci[0] > 0)}


def fold_membership(indices, runs):
    membership = {int(j): i for i, run in enumerate(runs) for j in run.held}
    return np.array([membership[j] for j in indices])


def pick_baseline(part, groups, membership, scores):
    outputs = {name: answers(part.dialogues, top, fit_thresholds(part, top))
               for name, top in scores.items()}
    comparisons = {name: compare(part, groups, membership, outputs["SIMPLE"], outputs[name])
                   for name in NAMES[1:]}
    selected = max(
        (name for name in comparisons if comparisons[name]["passes"]),
        key=lambda name: comparisons[name]["delta"], default="SIMPLE",
    )
    return selected, comparisons


def target_error(summary, branch):
    if branch == "cross_message":
        return sum(x["cross_message_wrong_top"] for x in summary["errors"].values())
    # Знаменатели по вертикалям те же, что и при расчёте Macro-F1.
    return sum((summary["errors"][v]["false_price"] +
                summary["errors"][v]["abstained_correct_top"]) / max(
                    summary["metrics"]["verticals"][v]["P"] + summary["metrics"]["verticals"][v]["T"], 1
                ) / 4 for v in VERTICALS)


def validation_summary(part, runs, name, thresholds):
    output = [NONE] * len(part.dialogues)
    fold_reports = []
    for run, threshold in zip(runs, thresholds, strict=True):
        pred, report = diagnostics(subset(part, run.held), run.scores[name], threshold)
        fold_reports.append(report)
        for index, answer in zip(run.held, pred, strict=True):
            output[index] = answer
    errors = {v: Counter() for v in VERTICALS}
    for fold_report in fold_reports:
        for v in VERTICALS:
            errors[v].update(fold_report["errors"][v])
    return output, {"metrics": experiments.official_metric(part, output), "errors": errors, "folds": fold_reports}


def save_final(part, config, thresholds, output, name):
    matrices, encoders = fit_blocks(part, None, config.blocks)
    model = fit_lr(config, matrix(matrices, config.blocks, 0), candidate_labels(part))
    joblib.dump({"encoders": encoders, "classifier": model, "blocks": config.blocks,
                 "thresholds": thresholds, "config": asdict(config), "extraction": features.EXTRACTION},
                output / f"{name}.joblib", compress=3)


def nested_report(part, indices, row_indices, groups, outer, inner):
    def describe(run):
        return {"train": row_indices[run.train].tolist(), "held": row_indices[run.held].tolist(),
                "train_groups": int(len(np.unique(groups[run.train]))),
                "held_groups": int(len(np.unique(groups[run.held]))),
                "held_stats": experiments.partition_stats(subset(part, run.held))}

    return {"outer_seed": 42, "inner_seed": 43, "splitter": "StratifiedGroupKFold",
            "rows": row_indices[indices].tolist(), "groups": groups[indices].tolist(),
            "folds": [{"outer": describe(run), "inner": [describe(fold) for fold in subfolds]}
                      for run, subfolds in zip(outer, inner, strict=True)]}


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    part, row_indices, groups, integrity = read_train()
    indices = np.arange(len(row_indices))
    strata = np.array([f"{dl.vertical}_{target != NONE}"
                       for dl, target in zip(part.dialogues, part.targets, strict=True)])
    outer = [Split(a, b, {}, {}, {}) for a, b in folds(indices, strata, groups, 42)]
    inner = [[Split(a, b, {}, {}, {}) for a, b in folds(run.train, strata, groups, 43)] for run in outer]
    membership = fold_membership(indices, outer)
    configs = dict(zip(NAMES, (experiments.E3, experiments.E4, replace(experiments.E4, name="E4_C3", C=3.0),
                              replace(experiments.E4, name="E4_balanced", class_weight="balanced")), strict=True))
    versions = {"python": platform.python_version(),
                **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib")}}
    experiments.write_json(output / "splits.json", nested_report(part, indices, row_indices, groups, outer, inner))
    experiments.write_json(output / "protocol.json", {"configs": {n: asdict(c) for n, c in configs.items()},
                 "integrity": integrity, "environment": versions, "branches": BRANCHES,
                 "shrinkage": SHRINKAGE, "min_prices": MIN_PRICES, "bootstraps": BOOTSTRAPS,
                 "extraction": features.EXTRACTION, "solver": "liblinear", "max_iter": experiments.MAX_ITER})
    phase = time.perf_counter()
    calibration, parents, inner_choices = [], [], []
    for i, (run_split, subfolds) in enumerate(zip(outer, inner, strict=True), 1):
        for split in (*subfolds, run_split):
            score_split(part, split, configs, experiments.E4.blocks)
        cal = subset(part, run_split.train)
        tops = {name: pooled(run_split.train, subfolds, name) for name in NAMES}
        parent, comparisons = pick_baseline(cal, groups[run_split.train],
                                            fold_membership(run_split.train, subfolds), tops)
        calibration.append((cal, tops))
        inner_choices.append({"parent": parent, "comparisons": comparisons})
        parents.append(parent)
        run_split.scores["parent"] = run_split.scores[parent]
        # Для сравнения с дополнительным блоком нужны только матрицы выбранной модели.
        for split in (*subfolds, run_split):
            split.matrices = {b: split.matrices[b] for b in configs[parent].blocks}
        print(f"1/3 LR, внешний фолд {i}/3, опора {parent}", flush=True)
    thresholds = {name: [fit_thresholds(cal, top[name]) for cal, top in calibration] for name in NAMES}
    thresholds["parent"] = [thresholds[p][i] for i, p in enumerate(parents)]
    outputs, reports = {}, {}

    def summarize(name):
        outputs[name], reports[name] = validation_summary(part, outer, name, thresholds[name])

    for name in (*NAMES, "parent"):
        summarize(name)
    baseline_seconds = time.perf_counter() - phase
    experiments.write_json(output / "baseline.json", {"reports": reports, "inner_choices": inner_choices,
                 "seconds": baseline_seconds})

    phase = time.perf_counter()
    thresholds[BRANCHES[0]] = [fit_thresholds(cal, tops[parent], shrink=True)
                               for (cal, tops), parent in zip(calibration, parents, strict=True)]
    for split in outer:
        split.scores[BRANCHES[0]] = split.scores["parent"]
    summarize(BRANCHES[0])
    threshold_seconds = time.perf_counter() - phase
    print("2/3 Пороги по вертикалям проверены на внешних группах", flush=True)

    phase = time.perf_counter()
    thresholds[BLOCK] = []
    for i, (run_split, subfolds, parent) in enumerate(zip(outer, inner, parents, strict=True)):
        base = configs[parent]
        extra = replace(base, name=BLOCK, blocks=(*base.blocks, BLOCK))
        for split in (*subfolds, run_split):
            score_split(part, split, {BLOCK: extra}, (BLOCK,))
            split.matrices.clear()
        scores = pooled(run_split.train, subfolds, BLOCK)
        thresholds[BLOCK].append(fit_thresholds(calibration[i][0], scores))
        print(f"3/3 Межрепличные признаки, внешний фолд {i+1}/3", flush=True)
    summarize(BLOCK)
    context_seconds = time.perf_counter() - phase

    comparisons = {name: compare(part, groups, membership, outputs["SIMPLE"], outputs[name])
                   for name in (*NAMES[1:], "parent", *BRANCHES)}
    by_parent = {}
    for name in BRANCHES:
        paired = compare(part, groups, membership, outputs["parent"], outputs[name])
        paired["target_error_control"] = target_error(reports["parent"], name)
        paired["target_error_variant"] = target_error(reports[name], name)
        paired["passes_target"] = paired["target_error_variant"] < paired["target_error_control"]
        by_parent[name] = paired
    full_scores = {name: pooled(indices, outer, name) for name in NAMES}
    eligible = [name for name in NAMES[1:] if comparisons[name]["passes"]]
    selected = max(eligible, key=lambda name: comparisons[name]["delta"], default="SIMPLE")
    # Эффект ветви можно приписать одной опорной модели, если её выбрали на всех фолдах.
    eligible_branches = [name for name in BRANCHES if set(parents) == {selected}
                         and by_parent[name]["passes"] and by_parent[name]["passes_target"]
                         and comparisons[name]["passes"]]
    branch = max(eligible_branches, key=lambda name: by_parent[name]["delta"], default=None)
    best_config = configs[selected]
    if branch == BLOCK:
        best_config = replace(best_config, name=BLOCK, blocks=(*best_config.blocks, BLOCK))
    simple_t = fit_thresholds(part, full_scores["SIMPLE"])
    best_t = fit_thresholds(part, pooled(indices, outer, BLOCK) if branch == BLOCK else full_scores[selected],
                            shrink=branch == BRANCHES[0])
    refit = time.perf_counter()
    save_final(part, configs["SIMPLE"], simple_t, output, "SIMPLE")
    if best_config == configs["SIMPLE"] and best_t == simple_t:
        shutil.copyfile(output / "SIMPLE.joblib", output / "BEST.joblib")
    else:
        save_final(part, best_config, best_t, output, "BEST")
    frozen = {"selected": selected, "branch": branch, "environment": versions, "integrity": integrity,
              "models": {"BEST": {"config": asdict(best_config), "thresholds": best_t},
                         "SIMPLE": {"config": asdict(configs["SIMPLE"]), "thresholds": simple_t}}}
    for name, item in frozen["models"].items():
        item["sha256"] = digest(output / f"{name}.joblib")
    experiments.write_json(output / "frozen_config.json", frozen)
    memory = psutil.Process().memory_info()
    report = {"coverage": experiments.partition_stats(part), "reports": reports, "comparisons_to_simple": comparisons,
              "comparisons_to_parent": by_parent, "inner_choices": inner_choices, "selection": frozen,
              "timings": {"baseline": baseline_seconds, BLOCK: context_seconds, BRANCHES[0]: threshold_seconds,
                          "refit": time.perf_counter() - refit, "wall": time.perf_counter() - start,
                          "peak_rss_bytes": getattr(memory, "peak_wset", None),
                          "folds": [{"outer": run_split.timings, "inner": [r.timings for r in subfolds]}
                                    for run_split, subfolds in zip(outer, inner, strict=True)]}}
    experiments.write_json(output / "cv.json", report)
    print(f"Конфигурации заморожены. BEST: {selected}, ветвь: {branch}", flush=True)


def validate(output):
    destination = output / "validation.json"
    if destination.exists():
        raise FileExistsError(destination)
    start = time.perf_counter()
    models = {n: load_frozen(output, n) for n in ("BEST", "SIMPLE")}
    part = experiments.read_validation(DATA_DIR)
    reports = {}
    for name, model in models.items():
        now = time.perf_counter()
        _, reports[name] = diagnostics(part, top_scores(part.dialogues, model), model["thresholds"])
        reports[name]["predict_and_score_seconds"] = time.perf_counter() - now
    with destination.open("x", encoding="utf-8") as stream:
        json.dump({"models": reports, "coverage": experiments.partition_stats(part),
                   "seconds": time.perf_counter() - start}, stream, indent=2)
    for name, result in reports.items():
        print(f"{name}: {result['metrics']['macro_f1']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run")
    sub.add_parser("validate")
    predict = sub.add_parser("predict")
    predict.add_argument("--model", choices=("BEST", "SIMPLE"), default="BEST")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.command == "run":
            run(args.output)
        elif args.command == "validate":
            validate(args.output)
        else:
            predict_csv(args.input, args.predictions, load_frozen(args.output, args.model))


if __name__ == "__main__":
    main()
