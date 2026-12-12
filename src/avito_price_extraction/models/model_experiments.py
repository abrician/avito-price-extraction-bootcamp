"""Обучение на fit, выбор на dev и оценка замороженных конфигураций на validation."""

import argparse
import csv
import gzip
import hashlib
import json
import platform
import re
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from avito_price_extraction import NONE, SEED, VERTICALS
from avito_price_extraction.data import dialogue_data
from avito_price_extraction.evaluation.metrics import metric
from avito_price_extraction.extraction import candidate_generator as generator
from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.models.inference import read_dialogues, write_predictions
from avito_price_extraction.paths import ARTIFACTS_DIR, DATA_DIR


OUTPUT = ARTIFACTS_DIR / "stage3"
SIMPLE_GAP = 0.01
MAX_ITER = 500


@dataclass(frozen=True)
class Config:
    name: str
    blocks: tuple[str, ...]
    C: float = 1.0
    class_weight: str | None = None


E1 = Config("E1", ("words",))
E2 = Config("E2", ("chars",))
E3 = Config("E3", ("words", "chars"))
E4 = Config("E4", (*E3.blocks, "neighbors"))
E5 = Config("E5", (*E4.blocks, "structured"))
CORE_CONFIGS = (E1, E2, E3, E4, E5)


@dataclass
class LabeledPart:
    dialogues: list[features.Dialogue]
    targets: list[str]
    candidate_labels: list[int]


def candidate_from_record(record):
    fields = dict(record)
    for key in ("value", "mantissa"):
        if fields[key] is not None:
            fields[key] = Decimal(fields[key])
    for key in ("previous_message", "next_message"):
        if fields[key] is not None:
            fields[key] = tuple(fields[key])
    return generator.Candidate(**fields)


def read_export(part, export_dir, rows):
    result = LabeledPart([], [], [])
    seen = set()
    with (gzip.open(export_dir / f"{part}_features.jsonl.gz", "rt", encoding="utf-8") as feature_stream,
          gzip.open(export_dir / f"{part}_labels.jsonl.gz", "rt", encoding="utf-8") as labels):
        for feature_line, label_line in zip(feature_stream, labels, strict=True):
            feature, label = json.loads(feature_line), json.loads(label_line)
            index = feature["row_index"]
            if index != label["row_index"] or index not in rows or index in seen:
                raise ValueError("Несогласованные строки экспорта Stage 2")
            seen.add(index)
            row = rows[index]
            candidates = tuple(candidate_from_record(record) for record in feature["candidates"])
            expected_labels = generator.candidate_labels(candidates, row.target)
            if (feature["vertical"] != row.vertical or expected_labels != label["candidate_labels"]
                    or label["has_price"] != (row.target != NONE)):
                raise ValueError("Экспорт Stage 2 расходится с исходной разметкой")
            for candidate in candidates:
                if not 0 <= candidate.message_index < len(row.messages):
                    raise ValueError("Индекс реплики в экспорте за границами диалога")
                seller, message = row.messages[candidate.message_index]
                if (seller or candidate.vertical != row.vertical
                        or not 0 <= candidate.start < candidate.end <= len(message)
                        or message[candidate.start:candidate.end] != candidate.text):
                    raise ValueError("Некорректные координаты кандидата Stage 2")
            result.dialogues.append(features.Dialogue(row.vertical, len(row.messages), candidates))
            result.targets.append(row.target)
            result.candidate_labels.extend(expected_labels)
    if seen != rows.keys():
        raise ValueError("Экспорт не покрывает все строки сохранённого разбиения")
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_fit_dev(data_dir, export_dir, split_path):
    manifest = read_json(export_dir / "export_manifest.json")
    split = read_json(split_path)
    train_path = data_dir / "train.csv"
    with train_path.open("rb") as stream:
        train_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if (manifest["schema_version"] != generator.SCHEMA_VERSION or manifest["config"] != features.EXTRACTION
            or manifest["seed"] != SEED or split["seed"] != SEED
            or manifest["train_sha256"] != train_hash or split["train_sha256"] != train_hash):
        raise ValueError("Манифесты не соответствуют train, seed 42 или схеме composite")
    membership = {index: name for name in ("fit", "dev") for index in split[name]}
    if len(membership) != len(split["fit"]) + len(split["dev"]):
        raise ValueError("Повторяющиеся строки в манифесте fit/dev")

    with train_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = []
        for index, row in enumerate(csv.DictReader(stream)):
            messages = dialogue_data.parse_payload(row["payload"])
            rows.append(dialogue_data.Row(index, row["chat_id"], row["vertical"], messages,
                                   row["target"], dialogue_data.signature(messages) if messages else None))
    if len(rows) <= max(membership) or min(membership) < 0:
        raise ValueError("Сохранённое разбиение выходит за границы train")
    for group in dialogue_data.group_rows(rows):
        if len({membership[row.index] for row in group if row.index in membership}) > 1:
            raise ValueError("Одна группа связанных диалогов попала в fit и dev")

    parts = {}
    repeated_ids = {}
    for name in ("fit", "dev"):
        part_rows = {index: rows[index] for index in split[name]}
        parts[name] = read_export(name, export_dir, part_rows)
        counts = partition_stats(parts[name])["counts"]["all"]
        if any(counts[key] != value for key, value in manifest["partitions"][name].items()):
            raise ValueError("Число строк или классов расходится с манифестом Stage 2")
        repeated_ids[name] = len(part_rows) - len({row.chat_id for row in part_rows.values()})
    return parts, {"seed": SEED, "train_sha256": train_hash, "shared_groups": 0,
                   "extra_rows_with_repeated_id": repeated_ids}


def read_validation(data_dir):
    part = LabeledPart([], [], [])
    ids = set()
    with (data_dir / "val.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["chat_id"] in ids:
                raise ValueError("Повторяющиеся идентификаторы в validation")
            ids.add(row["chat_id"])
            dialogue = features.Dialogue.from_messages(dialogue_data.parse_payload(row["payload"]), row["vertical"])
            part.dialogues.append(dialogue)
            part.targets.append(row["target"])
            part.candidate_labels.extend(generator.candidate_labels(dialogue.candidates, row["target"]))
    return part


def official_metric(part, answers):
    labels = {index: (dialogue.vertical, target) for index, (dialogue, target) in enumerate(
        zip(part.dialogues, part.targets, strict=True),
    )}
    return metric(labels, dict(enumerate(answers)))


def partition_stats(part):
    counts = {name: Counter() for name in ("all", *VERTICALS)}
    oracle = []
    for dialogue, target in zip(part.dialogues, part.targets, strict=True):
        labels = generator.candidate_labels(dialogue.candidates, target)
        hits = sum(labels)
        oracle.append(target if hits else NONE)
        update = dict(dialogues=1, candidates=len(labels), positive_candidates=hits,
                      negative_candidates=len(labels) - hits, positive_dialogues=int(target != NONE),
                      covered_positive_dialogues=int(hits > 0), multi_positive_dialogues=int(hits > 1),
                      no_candidates=int(not labels), positive_no_candidates=int(not labels and target != NONE),
                      positive_uncovered=int(target != NONE and not hits),
                      repeated_text_dialogues=int(len({c.text for c in dialogue.candidates}) < len(labels)))
        counts["all"].update(update)
        counts[dialogue.vertical].update(update)
    coverage = {name: c["covered_positive_dialogues"] / c["positive_dialogues"] if c["positive_dialogues"] else 0
                for name, c in counts.items()}
    return {"counts": counts, "coverage": coverage, "oracle": official_metric(part, oracle)}


def tune_threshold(part, best):
    """Точный перебор различных наборов ответов по P, T и C официальной метрики."""
    vertical_indices = {name: index for index, name in enumerate(VERTICALS)}
    predicted = []
    true_counts = np.zeros(len(vertical_indices), dtype=int)
    for dialogue, target, (candidate, score) in zip(part.dialogues, part.targets, best, strict=True):
        vertical = vertical_indices[dialogue.vertical]
        true_counts[vertical] += target != NONE
        if candidate is not None and score > 0:
            predicted.append((score, vertical, target != NONE and candidate.text == target))
    if not predicted:
        return 1.0

    predicted.sort(key=lambda item: item[0], reverse=True)
    scores, verticals, correct = map(np.asarray, zip(*predicted, strict=True))
    one_hot = np.eye(len(vertical_indices), dtype=int)[verticals]
    p = np.cumsum(one_hot, axis=0)
    c = np.cumsum(one_hot * correct[:, None], axis=0)
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    denominator = p[ends] + true_counts
    f1 = np.divide(2 * c[ends], denominator, out=np.zeros_like(denominator, dtype=float),
                   where=denominator != 0).mean(axis=1)
    # Первая позиция при равном Macro-F1 соответствует более строгому порогу.
    if f1.max() == 0:
        return 1.0
    end = int(ends[f1.argmax()])
    upper = float(scores[end])
    lower = float(scores[end + 1]) if end + 1 < len(scores) else 0.0
    midpoint = (upper + lower) / 2
    return midpoint if midpoint < upper else lower


def related_boundaries(candidate, target):
    """Проверяет пересечение с вхождением эталона в той же реплике."""
    window = candidate.left_context + candidate.text + candidate.right_context
    left = len(candidate.left_context)
    right = left + len(candidate.text)
    return any(match.start() < right and match.start() + len(target) > left
               for match in re.finditer(rf"(?={re.escape(target)})", window))


def diagnose_errors(part, best, threshold):
    results = {name: Counter() for name in ("all", *VERTICALS)}
    for dialogue, target, (candidate, score) in zip(part.dialogues, part.targets, best, strict=True):
        covered = target != NONE and any(c.text == target for c in dialogue.candidates)
        accepted = candidate is not None and score > threshold
        if target == NONE:
            category = "false_price" if accepted else "correct_none"
        elif accepted and candidate.text == target:
            category = "exact_price"
        elif accepted:
            boundary = related_boundaries(candidate, target)
            category = "wrong_boundary" if boundary else "wrong_candidate"
            category += "_covered" if covered else "_uncovered"
        elif covered:
            category = "abstained_correct_top" if candidate.text == target else "abstained_wrong_top"
        else:
            category = "abstained_uncovered" if dialogue.candidates else "abstained_no_candidates"
        results["all"][category] += 1
        results[dialogue.vertical][category] += 1
    return results


def fit_feature_blocks(fit, dev):
    encoders, fit_blocks, dev_blocks, details = {}, {}, {}, {}
    for name in E5.blocks:
        start = time.perf_counter()
        encoder = features.make_encoder(name)
        fit_blocks[name] = encoder.fit_transform(features.feature_rows(fit.dialogues, name)).tocsr()
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        dev_blocks[name] = encoder.transform(features.feature_rows(dev.dialogues, name)).tocsr()
        details[name] = {"fit_seconds": fit_seconds, "dev_seconds": time.perf_counter() - start,
                         "features": fit_blocks[name].shape[1], "params": encoder.get_params()}
        details[name]["params"]["dtype"] = np.dtype(details[name]["params"]["dtype"]).name
        encoders[name] = encoder
    return encoders, fit_blocks, dev_blocks, details


def run_experiment(config, fit, dev, fit_blocks, dev_blocks, details, baseline):
    start = time.perf_counter()
    fit_matrix = features.combine_blocks(fit_blocks, config.blocks)
    classifier = LogisticRegression(solver="liblinear", max_iter=MAX_ITER, random_state=SEED,
                                    C=config.C, class_weight=config.class_weight)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier.fit(fit_matrix, fit.candidate_labels)
    classifier_seconds = time.perf_counter() - start

    start = time.perf_counter()
    dev_matrix = features.combine_blocks(dev_blocks, config.blocks)
    best = features.top_candidates(dev.dialogues, classifier.predict_proba(dev_matrix)[:, 1])
    classifier_dev_seconds = time.perf_counter() - start
    threshold = tune_threshold(dev, best)
    scores = official_metric(dev, features.choose_answers(best, threshold))
    fit_best = features.top_candidates(fit.dialogues, classifier.predict_proba(fit_matrix)[:, 1])
    fit_metrics = official_metric(fit, features.choose_answers(fit_best, threshold))
    result = {
        "config": asdict(config), "metrics": scores, "fit_metrics": fit_metrics, "threshold": threshold,
        "delta_baseline": scores["macro_f1"] - baseline,
        "fit_dev_gap": fit_metrics["macro_f1"] - scores["macro_f1"],
        "fit_seconds": classifier_seconds + sum(details[b]["fit_seconds"] for b in config.blocks),
        "predict_seconds": classifier_dev_seconds + sum(details[b]["dev_seconds"] for b in config.blocks),
        "classifier_seconds": classifier_seconds, "iterations": int(classifier.n_iter_[0]),
        "convergence_warnings": [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)],
        "errors": diagnose_errors(dev, best, threshold),
    }
    print(f"{config.name}: dev={scores['macro_f1']:.6f}, threshold={threshold:.6f}", flush=True)
    return result, classifier


def train(args):
    parts, integrity = read_fit_dev(args.data, args.export, args.split_manifest)
    fit, dev = parts["fit"], parts["dev"]
    baseline = read_json(args.export / "dev.json")["legacy_rule"]["macro_f1"]
    encoders, fit_blocks, dev_blocks, details = fit_feature_blocks(fit, dev)
    experiments, classifiers = {}, {}

    def run(config):
        experiments[config.name], classifiers[config.name] = run_experiment(
            config, fit, dev, fit_blocks, dev_blocks, details, baseline,
        )

    def quality(name):
        return experiments[name]["metrics"]["macro_f1"]

    for config in CORE_CONFIGS:
        run(config)
    strongest = max(CORE_CONFIGS, key=lambda config: quality(config.name))
    for tag, regularization, weighting in (("C0.3", 0.3, None), ("C3", 3.0, None),
                                           ("balanced", 1.0, "balanced")):
        run(replace(strongest, name=f"{strongest.name}_{tag}", C=regularization, class_weight=weighting))
    simple = max((config for config in CORE_CONFIGS if len(config.blocks) < len(strongest.blocks)),
                 key=lambda config: quality(config.name), default=None)
    if simple is not None:
        run(replace(simple, name=f"{simple.name}_C3", C=3.0))

    best = max(experiments, key=quality)
    best_size = len(experiments[best]["config"]["blocks"])
    simple_options = [name for name in experiments if len(experiments[name]["config"]["blocks"]) < best_size
                      and quality(best) - quality(name) <= SIMPLE_GAP]
    selected = {"BEST": best}
    if simple_options:
        selected["SIMPLE"] = min(simple_options, key=lambda name: (
            len(experiments[name]["config"]["blocks"]), -quality(name),
        ))

    frozen = {name: {"config": {**item["config"], "blocks": list(item["config"]["blocks"])},
                     "threshold": item["threshold"]}
              for name, item in experiments.items()}
    report = {
        "integrity": integrity, "extraction": features.EXTRACTION, "baseline_macro_f1": baseline,
        "environment": {"python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib")}},
        "classifier": {"solver": "liblinear", "max_iter": MAX_ITER, "random_state": SEED},
        "simple_gap": SIMPLE_GAP, "selected": selected, "feature_blocks": details,
        "partitions": {name: partition_stats(part) for name, part in parts.items()}, "experiments": experiments,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    bundle = {"encoders": encoders, "classifiers": classifiers, "frozen": frozen, "selected": selected}
    joblib.dump(bundle, args.output / "experiments.joblib", compress=3)
    for alias, name in selected.items():
        joblib.dump(frozen_model(bundle, name), args.output / f"{alias}.joblib", compress=3)
    write_json(args.output / "dev.json", report)
    write_json(args.output / "frozen_config.json", {"experiments": frozen, "selected": selected})
    print(json.dumps({"selected": selected}, ensure_ascii=False))


def frozen_model(bundle, name):
    item = bundle["frozen"][name]
    config = item["config"]
    blocks = config["blocks"]
    return {"blocks": blocks, "encoders": {block: bundle["encoders"][block] for block in blocks},
            "classifier": bundle["classifiers"][name], "threshold": item["threshold"],
            "config": config, "extraction": features.EXTRACTION}


def validate(args):
    bundle = joblib.load(args.output / "experiments.joblib")
    if read_json(args.output / "frozen_config.json") != {"experiments": bundle["frozen"], "selected": bundle["selected"]}:
        raise ValueError("Модели не соответствуют замороженным конфигурациям")
    start = time.perf_counter()
    part = read_validation(args.data)
    extraction_seconds = time.perf_counter() - start
    baseline = read_json(args.export / "validation.json")["legacy_rule"]["macro_f1"]
    matrices, seconds = {}, {}
    for name, encoder in bundle["encoders"].items():
        start = time.perf_counter()
        matrices[name] = encoder.transform(features.feature_rows(part.dialogues, name)).tocsr()
        seconds[name] = time.perf_counter() - start
    experiments = {}
    for name, item in bundle["frozen"].items():
        start = time.perf_counter()
        config, threshold = item["config"], item["threshold"]
        matrix = features.combine_blocks(matrices, config["blocks"])
        best = features.top_candidates(part.dialogues, bundle["classifiers"][name].predict_proba(matrix)[:, 1])
        answers = features.choose_answers(best, threshold)
        predict_seconds = time.perf_counter() - start + sum(seconds[b] for b in config["blocks"])
        scores = official_metric(part, answers)
        experiments[name] = {"config": config, "threshold": threshold, "metrics": scores,
                             "delta_baseline": scores["macro_f1"] - baseline, "predict_seconds": predict_seconds,
                             "errors": diagnose_errors(part, best, threshold)}
        print(f"{name}: validation={scores['macro_f1']:.6f}", flush=True)
    write_json(args.output / "validation.json", {"selected": bundle["selected"], "experiments": experiments,
                                                "baseline_macro_f1": baseline, "partition": partition_stats(part),
                                                "read_and_extract_seconds": extraction_seconds})


def predict_csv(source, destination, model):
    ids, dialogues = read_dialogues(source)
    answers = features.predict_dialogues(dialogues, model)
    write_predictions(destination, ids, answers)
    return len(answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--export", type=Path, default=ARTIFACTS_DIR / "stage2")
    parser.add_argument("--split-manifest", type=Path, default=ARTIFACTS_DIR / "stage1/train_split.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("train")
    phases.add_parser("validate")
    predict = phases.add_parser("predict")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--predictions", type=Path, required=True)
    predict.add_argument("--model", default="BEST", help="BEST, SIMPLE или имя эксперимента из frozen_config.json")
    args = parser.parse_args()
    if args.phase == "train":
        train(args)
    elif args.phase == "validate":
        validate(args)
    else:
        if args.model in ("BEST", "SIMPLE"):
            path = args.output / f"{args.model}.joblib"
            if not path.is_file():
                parser.error(f"Модель {args.model} отсутствует в каталоге Stage 3")
            model = joblib.load(path)
        else:
            bundle = joblib.load(args.output / "experiments.joblib")
            if args.model not in bundle["frozen"]:
                parser.error("Неизвестное имя эксперимента Stage 3")
            model = frozen_model(bundle, args.model)
        print(f"Записано предсказаний: {predict_csv(args.input, args.predictions, model)}")


if __name__ == "__main__":
    main()
