"""Сравнение покрытия генераторов и экспорт кандидатов по сохранённому разбиению."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter
from dataclasses import asdict

from avito_price_extraction import NONE, SEED, VERTICALS
from avito_price_extraction.data import dialogue_data
from avito_price_extraction.evaluation.metrics import metric
from avito_price_extraction.extraction import candidate_generator as generator
from avito_price_extraction.extraction.baseline import candidates as baseline_candidates, predict
from avito_price_extraction.paths import ARTIFACTS_DIR, DATA_DIR

FORMAT_MARKERS = {
    "rubles": r"[₽]|(?:руб(?:л(?:ей|я|ь)?)?|р|rub)\.?$",
    "rate": r"(?:[/\\]|\bв\s+|\bза\s+)\s*(?:мес\w*|сут\w*|день|час)\.?$",
    "compound_thousands": r"(?:т\s*\.?\s*р|тыс\.?\s*р(?:уб\w*)?)\.?$",
    "colloquial_scale": r"(?:тыщ\w*|косар\w*|лям\w*|лимон\w*|мильон\w*|тыр\w*|[mм])\.?$",
    "dots_as_groups": r"\d(?:\.\d{3}){2,}(?!\d)",
    "loose_digit_group": r"\b\d{4,}[ \u00a0\u202f]\d{3}\b",
}


def load_rows(path, indices=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if indices is None or index in indices:
                yield index, row["vertical"], dialogue_data.parse_payload(row["payload"]), row["target"]


def load_parts(path, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["seed"] != SEED
            or manifest["train_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError("Исходный train не соответствует сохранённому разбиению")
    partitions = {name: set(manifest[name]) for name in ("fit", "dev")}
    if partitions["fit"] & partitions["dev"]:
        raise ValueError("Пересечение строк fit и dev")
    return partitions


def diagnose(target, buyer, candidate_texts):
    """Фиксированные категории. Фрагменты и идентификаторы не входят в результат."""
    if not any(target in text for text in buyer):
        return "absent_from_buyer", []
    flags = []
    if not re.search(r"\d", target):
        flags.append("without_digits")
    if re.search(r"[₽€$]|(?:руб(?:л\w*)?|(?<![а-яё])р|rub|rur|доллар\w*|usd|eur|у\.е\.)\.?$", target, re.I):
        flags.append("currency_suffix_or_symbol")
    if re.search(r"(?:[кk]|тыс\w*|т\.?р\.?|тыщ\w*)\.?$", target, re.I):
        flags.append("thousands")
    if re.search(r"(?:млн|миллион\w*|млрд|лям\w*|[mм])\.?$", target, re.I):
        flags.append("millions_or_billions")
    if re.search(r"[^\S ]", target):
        flags.append("unusual_space")
    if re.search(r"\d[.,]\d", target):
        flags.append("decimal_or_dot_groups")
    if re.search(r"\d(?:[^\d]*?)(?:[-–—−]|\bдо\b)\s*\d", target, re.I):
        flags.append("range")
    if re.search(r"\b(?:тыс|млн|млрд|руб|т\.?\s*р|р)\.|\d\s*[кКkKмМmMрР]$", target):
        flags.append("abbreviation")
    if target != target.lower():
        flags.append("uppercase")
    if target != target.strip() or target.endswith((".", "?", "!", ",")):
        flags.append("edge_punctuation_or_space")
    flags.extend(name for name, pattern in FORMAT_MARKERS.items()
                 if re.search(pattern, target, re.I))
    if any(fragment and target in fragment for fragment in candidate_texts):
        return "candidate_wider", flags
    if any(fragment and fragment in target for fragment in candidate_texts):
        return "candidate_narrower", flags
    return "no_containment", flags


def miss_summary(rows):
    summary = {vertical: Counter() for vertical in ("all", *VERTICALS)}
    for _, vertical, messages, target in rows:
        if target == NONE:
            continue
        buyer = [text for side, text in messages if not side]
        texts = {fragment for fragment, _, _ in baseline_candidates(buyer)}
        if target in texts:
            continue
        reason, flags = diagnose(target, buyer, texts)
        for key in ("all", vertical):
            summary[key].update(["misses", reason, *flags])
    return summary


def evaluate(rows, configs, diagnostics=False):
    results = {}
    labels = {index: (vertical, target) for index, vertical, _, target in rows}

    start = time.perf_counter()
    predictions = {
        index: predict(baseline_candidates(text for seller, text in messages if not seller))
        for index, _, messages, _ in rows
    }
    rule_seconds = time.perf_counter() - start
    baseline = metric(labels, predictions)

    for config in configs:
        counts = []
        oracle_predictions = {}
        misses = {vertical: Counter() for vertical in ("all", *VERTICALS)}
        extraction_seconds = 0.0
        for index, vertical, messages, target in rows:
            start = time.perf_counter()
            candidates = list(generator.generate_candidates(messages, vertical, config))
            extraction_seconds += time.perf_counter() - start
            counts.append(len(candidates))
            hit = any(generator.candidate_labels(candidates, target))
            oracle_predictions[index] = target if hit else NONE
            if diagnostics and not hit and target != NONE:
                reason, flags = diagnose(target, [text for seller, text in messages if not seller],
                                         {candidate.text for candidate in candidates})
                for key in ("all", vertical):
                    misses[key].update(["misses", reason, *flags])
        oracle = metric(labels, oracle_predictions)
        coverage = {name: score["recall"] for name, score in oracle["verticals"].items()}
        totals = oracle["verticals"].values()
        results[config] = {
            "coverage": coverage,
            "coverage_all": sum(score["C"] for score in totals) / sum(score["T"] for score in totals),
            "oracle": oracle,
            "mean_candidates": statistics.mean(counts),
            "median_candidates": statistics.median(counts),
            "p95_candidates": sorted(counts)[math.ceil(len(counts) * 0.95) - 1],
            "no_candidates_share": counts.count(0) / len(counts),
            "extraction_seconds": extraction_seconds,
        }
        if diagnostics:
            results[config]["misses"] = misses
    return {"dialogues": len(rows), "legacy_rule": baseline, "legacy_rule_seconds": rule_seconds,
            "configurations": results}


def export_part(rows, config, output, part):
    """Локальный набор признаков и независимые метки. Идентификаторы диалогов не экспортируются."""
    feature_path = output / f"{part}_features.jsonl.gz"
    label_path = output / f"{part}_labels.jsonl.gz"
    counts = Counter(dialogues=0, candidates=0, positive_candidates=0, positive_dialogues=0,
                     covered_positive_dialogues=0)
    with (gzip.open(feature_path, "wt", encoding="utf-8") as features_file,
          gzip.open(label_path, "wt", encoding="utf-8") as labels_file):
        for index, vertical, messages, target in rows:
            candidates = list(generator.generate_candidates(messages, vertical, config))
            labels = generator.candidate_labels(candidates, target)
            features = {"row_index": index, "vertical": vertical,
                        "candidates": [asdict(candidate) for candidate in candidates]}
            label_record = {"row_index": index, "has_price": target != NONE,
                            "candidate_labels": labels}
            features_file.write(json.dumps(features, ensure_ascii=False, default=str) + "\n")
            labels_file.write(json.dumps(label_record) + "\n")
            counts.update(dialogues=1, candidates=len(candidates), positive_candidates=sum(labels),
                          positive_dialogues=int(target != NONE),
                          covered_positive_dialogues=int(any(labels)))
    return counts


def save_report(output, filename, report):
    output.mkdir(parents=True, exist_ok=True)
    (output / filename).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def brief(report):
    configurations = report["configurations"]
    keys = ("coverage", "coverage_all", "mean_candidates", "median_candidates", "p95_candidates",
            "no_candidates_share", "extraction_seconds")
    return {
        "dialogues": report["dialogues"],
        "legacy_rule_macro_f1": report["legacy_rule"]["macro_f1"],
        "configurations": {
            name: {**{key: score[key] for key in keys}, "oracle_macro_f1": score["oracle"]["macro_f1"]}
            for name, score in configurations.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("analyze-fit", "dev", "final", "export-train"))
    parser.add_argument("--config", choices=generator.CONFIGS[1:])
    args = parser.parse_args()
    path = DATA_DIR / "train.csv"
    manifest = ARTIFACTS_DIR / "stage1/train_split.json"
    output = ARTIFACTS_DIR / "stage2"
    if args.phase in ("final", "export-train") and args.config is None:
        parser.error("--config обязателен после экспериментов на dev")
    if args.phase == "final":
        rows = list(load_rows(DATA_DIR / "val.csv"))
        report = evaluate(rows, ("legacy", args.config), diagnostics=True)
        save_report(output, "validation.json", report)
        print(json.dumps(brief(report), indent=2))
        return
    parts = load_parts(path, manifest)
    if args.phase == "analyze-fit":
        report = miss_summary(load_rows(path, parts["fit"]))
        save_report(output, "fit_stage1_misses.json", report)
        print(json.dumps(report, indent=2))
    elif args.phase == "dev":
        report = evaluate(list(load_rows(path, parts["dev"])), generator.CONFIGS, diagnostics=True)
        save_report(output, "dev.json", report)
        print(json.dumps(brief(report), indent=2))
    else:
        output.mkdir(parents=True, exist_ok=True)
        report = {"schema_version": generator.SCHEMA_VERSION, "config": args.config,
                  "train_sha256": json.loads(manifest.read_text(encoding="utf-8"))["train_sha256"],
                  "seed": SEED, "partitions": {
                      part: export_part(load_rows(path, indices), args.config, output, part)
                      for part, indices in parts.items()
                  }}
        save_report(output, "export_manifest.json", report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
