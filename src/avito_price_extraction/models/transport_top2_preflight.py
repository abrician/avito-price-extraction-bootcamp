"""Проверка пересечений train и официальной validation перед Experiment 5."""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

from avito_price_extraction import VERTICALS
from avito_price_extraction.data.dialogue_data import Row, group_rows, overlap, parse_payload, signature
from avito_price_extraction.models.inference import digest
from avito_price_extraction.paths import ARTIFACTS_DIR, DATA_DIR, PROJECT_ROOT


OUTPUT = ARTIFACTS_DIR / "production/transport_top2"


def input_rows(path):
    """Строит записи аудита из chat_id, vertical и payload."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != ["chat_id", "payload", "target", "vertical"]:
            raise ValueError(f"{path.name}: неожиданные колонки CSV")
        rows = []
        for index, record in enumerate(reader):
            if None in record or any(record[field] is None for field in ("chat_id", "vertical", "payload")):
                raise ValueError(f"{path.name}: некорректная запись {index}")
            try:
                messages = parse_payload(record["payload"])
            except ValueError:
                messages = None
            rows.append(Row(index, record["chat_id"], record["vertical"], messages,
                            None, signature(messages) if messages else None))
    return rows


def intersections(train, validation, cohort):
    groups = group_rows([*train, *validation])
    train_members = {id(row) for row in train}
    combined = Counter()
    for group in groups:
        fit = [row for row in group if id(row) in train_members]
        val_count = len(group) - len(fit)
        if not fit or not val_count:
            continue
        stage4_count = sum(row.index in cohort for row in fit)
        combined.update(mixed_components=1, train_rows=len(fit), validation_rows=val_count,
                        stage4_rows=stage4_count, excluded_rows=len(fit) - stage4_count,
                        mixed_stage4_components=int(bool(stage4_count)),
                        validation_rows_in_mixed_stage4_components=val_count if stage4_count else 0)
    combined = {key: combined[key] for key in (
        "mixed_components", "train_rows", "validation_rows", "stage4_rows", "excluded_rows",
        "mixed_stage4_components", "validation_rows_in_mixed_stage4_components",
    )}
    return {
        "raw_train_direct": overlap(train, validation),
        "stage4_direct": overlap([row for row in train if row.index in cohort], validation),
        "connected_components_over_full_train_and_validation": combined,
    }


def audit():
    started = time.perf_counter()
    train_path, validation_path = DATA_DIR / "train.csv", DATA_DIR / "val.csv"
    stage1_path = ARTIFACTS_DIR / "stage1/train_split.json"
    stage4_path = ARTIFACTS_DIR / "stage4/splits.json"
    paths = (train_path, validation_path, stage1_path, stage4_path)
    hashes = {path.relative_to(PROJECT_ROOT).as_posix(): digest(path) for path in paths}
    train, validation = map(input_rows, (train_path, validation_path))
    stage1 = json.loads(stage1_path.read_text(encoding="utf-8-sig"))
    stage4 = json.loads(stage4_path.read_text(encoding="utf-8-sig"))
    cohort = set(stage4["rows"])
    validation_ids = {row.chat_id for row in validation}
    errors = []
    if stage1["train_sha256"] != hashes["data/train.csv"]:
        errors.append("stage1_train_hash_mismatch")
    if (len(train) != 19876 or len(cohort) != 19855 or len(stage4["rows"]) != len(cohort)
            or not cohort <= set(range(len(train))) or sorted(stage1["fit"] + stage1["dev"]) != sorted(cohort)):
        errors.append("stage4_cohort_mismatch")
    if (len(validation) != 3621 or len(validation_ids) != len(validation)
            or any(not row.valid for row in validation)):
        errors.append("invalid_validation_inputs")
    if any(not row.valid for row in train if row.index in cohort):
        errors.append("invalid_stage4_inputs")
    if any(digest(path) != hashes[path.relative_to(PROJECT_ROOT).as_posix()] for path in paths):
        errors.append("input_changed_during_audit")
    audit_result = intersections(train, validation, cohort)
    if audit_result["connected_components_over_full_train_and_validation"]["mixed_components"]:
        errors.append("raw_train_validation_overlap")
    return {
        "experiment": "Experiment 5 — Production Integration",
        "stage": "A",
        "status": "blocked" if errors else "passed",
        "blocking_findings": errors,
        "method": "Stage 1 signature (NFKC, casefold, whitespace, roles and message order) and group_rows",
        "validation_fields_used": ["chat_id", "vertical", "payload"],
        "input_sha256": hashes,
        "rows": {"raw_train": len(train), "stage4": len(cohort), "excluded_from_stage4": len(train) - len(cohort),
                 "validation": len(validation), "validation_unique_chat_id": len(validation_ids)},
        "validation_verticals": {vertical: sum(row.vertical == vertical for row in validation)
                                 for vertical in VERTICALS},
        **audit_result,
        "audit_code_sha256": {str(path.relative_to(PROJECT_ROOT).as_posix()): digest(path) for path in (
            Path(__file__).resolve(), PROJECT_ROOT / "src/avito_price_extraction/data/dialogue_data.py",
        )},
        "wall_seconds": time.perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ("", ".", ".."):
        parser.error("--run-id должен быть именем нового каталога версии")
    report = audit()
    output = OUTPUT / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    with (output / "preflight.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 2 if report["status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
