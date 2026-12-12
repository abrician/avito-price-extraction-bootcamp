"""Локальный аудит данных и оценка правил извлечения цены."""

import argparse
import csv
import hashlib
import json
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

from avito_price_extraction import NONE, SEED, VERTICALS
from avito_price_extraction.evaluation.metrics import metric
from avito_price_extraction.extraction.baseline import PRICE, candidates, predict
from avito_price_extraction.paths import ARTIFACTS_DIR, DATA_DIR


def parse_payload(payload):
    messages = json.loads(payload)
    if not isinstance(messages, list) or not all(
        isinstance(message, dict)
        and type(message.get("side")) is bool
        and isinstance(message.get("text"), str)
        for message in messages
    ):
        raise ValueError("Ожидался JSON-массив сообщений с полями side и text")
    return tuple((message["side"], message["text"]) for message in messages)


def signature(messages):
    normalized = [
        (side, " ".join(unicodedata.normalize("NFKC", text).casefold().split()))
        for side, text in messages
    ]
    return hashlib.sha256(json.dumps(normalized).encode()).digest()


@dataclass
class Row:
    index: int
    chat_id: str
    vertical: str
    messages: tuple | None
    target: str | None
    key: bytes | None

    @property
    def buyer(self):
        return [text for side, text in self.messages or () if not side]

    @property
    def valid(self):
        return (
            bool(self.chat_id.strip()) and self.vertical in VERTICALS
            and self.messages is not None
            and (self.target is None or bool(self.target.strip()))
        )


def read_split(directory, split):
    fields = ["chat_id", "vertical", "payload"]
    if split != "test":
        fields.append("target")
    rows = []
    missing = Counter()
    errors = Counter()
    raw_counts = Counter()
    with (directory / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(fields):
            raise ValueError(f"{split}: неожиданные колонки CSV")
        for index, record in enumerate(reader):
            if None in record or any(record[field] is None for field in fields):
                raise ValueError(f"{split}: неожиданное число полей в записи {index}")
            missing.update(field for field in fields if not record[field].strip())
            raw_key = tuple(record[field] for field in fields)
            raw_counts[hashlib.sha256(json.dumps(raw_key).encode()).digest()] += 1
            try:
                messages = parse_payload(record["payload"])
            except json.JSONDecodeError:
                errors["invalid_json"] += 1
                messages = None
            except ValueError:
                errors["invalid_message_schema"] += 1
                messages = None
            rows.append(Row(index, record["chat_id"], record["vertical"], messages,
                            record.get("target"), signature(messages) if messages else None))
    ids = Counter(row.chat_id for row in rows if row.chat_id.strip())
    exact = Counter(row.messages for row in rows if row.messages)
    groups = group_rows(rows)
    audit = {
        "rows": len(rows), "columns": fields,
        "types": dict.fromkeys(fields, "str"),
        "missing": {field: missing[field] for field in fields},
        "json_errors": {name: errors[name] for name in ("invalid_json", "invalid_message_schema")},
        "empty_dialogues": sum(row.messages == () for row in rows),
        "unknown_vertical": sum(row.vertical not in VERTICALS for row in rows),
        "unique_nonempty_ids": len(ids),
        "repeated_ids": sum(count > 1 for count in ids.values()),
        "duplicate_csv_rows": len(rows) - len(raw_counts),
        "exact_dialogue_duplicates": sum(exact.values()) - len(exact),
        "normalized_dialogue_duplicates": duplicate_count(rows, "key"),
        "target_conflict_groups": sum(target_conflict(group) for group in groups),
        "vertical_conflict_groups": sum(len({row.vertical for row in group}) > 1 for group in groups),
        "format_counts": dict(Counter(row.vertical if row.vertical in VERTICALS else "unknown"
                                    for row in rows)),
    }
    return rows, audit


def duplicate_count(rows, attribute):
    values = [value for row in rows if (value := getattr(row, attribute)) is not None]
    return len(values) - len(set(values))


def group_rows(rows):
    # Компоненты связности по chat_id или нормализованному диалогу.
    parents = list(range(len(rows)))
    first = {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, row in enumerate(rows):
        for key in (row.chat_id if row.chat_id.strip() else None, row.key):
            if key is not None:
                previous = first.setdefault(key, index)
                parents[root(index)] = root(previous)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[root(index)].append(row)
    return list(groups.values())


def target_conflict(group):
    return len({row.target for row in group if row.target and row.target.strip()}) > 1


def overlap(left, right):
    result = {}
    for name, key in (("chat_id", lambda row: row.chat_id if row.chat_id.strip() else None),
                      ("exact_dialogue", lambda row: row.messages or None),
                      ("normalized_dialogue", lambda row: row.key)):
        left_values = Counter(value for row in left if (value := key(row)) is not None)
        right_values = Counter(value for row in right if (value := key(row)) is not None)
        shared = left_values.keys() & right_values.keys()
        result[name] = {"keys": len(shared), "left_rows": sum(left_values[k] for k in shared),
                        "right_rows": sum(right_values[k] for k in shared)}
    return result


def split_train(rows, validation):
    # Связи с validation проверяются по входным полям даже через цепочки дублей.
    validation_ids = {row.chat_id for row in validation if row.chat_id.strip()}
    validation_keys = {row.key for row in validation if row.key is not None}
    cleaned = []
    groups = []
    removed = Counter()
    for group in group_rows(rows):
        if any(row.chat_id in validation_ids or row.key in validation_keys for row in group):
            removed["validation_overlap"] += len(group)
            continue
        if (target_conflict(group) or len({row.vertical for row in group}) > 1
                or any(not row.valid for row in group)):
            removed["invalid_or_conflicting_group"] += len(group)
            continue
        seen = set()
        for row in group:
            # Сохраняем отличия в исходном тексте для будущего извлечения.
            identity = ("empty", row.chat_id) if not row.messages else row.messages
            if identity in seen:
                removed["exact_duplicate"] += 1
                continue
            seen.add(identity)
            cleaned.append(row)
            groups.append(group[0].index)
    fit, dev = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                    .split(cleaned, groups=groups))
    parts = {name: sorted(cleaned[index].index for index in indices)
             for name, indices in (("fit", fit), ("dev", dev))}
    assert not {groups[index] for index in fit} & {groups[index] for index in dev}
    return parts, dict(removed)


def format_price(target):
    if not any(char.isdecimal() for char in target):
        return "word_only_or_other"
    match = PRICE.fullmatch(target)
    if not match:
        return "other_with_digits"
    return "+".join(name for name, value in (
        ("grouped", " " in "".join(" " if char.isspace() else char for char in match["number"])),
        ("decimal", match["decimal"]), ("unit", match["unit"]), ("currency", match["currency"]),
    ) if value) or "plain_digits"


def distribution(values):
    values = sorted(values)
    return {name: values[round((len(values) - 1) * fraction)] if values else None
            for name, fraction in (("min", 0), ("median", .5), ("p90", .9), ("max", 1))}


def eda(rows):
    result = {}
    for vertical in ("all", *VERTICALS):
        section = [row for row in rows if vertical == "all" or row.vertical == vertical]
        positive = [row for row in section if row.target and row.target.strip() and row.target != NONE]
        buyer_hits = sum(any(row.target in text for text in row.buyer) for row in positive)
        result[vertical] = {
            "rows": len(section), "none": sum(row.target == NONE for row in section),
            "positive": len(positive), "messages": distribution([len(row.messages) for row in section
                                                                  if row.messages is not None]),
            "buyer_messages": distribution([len(row.buyer) for row in section if row.messages is not None]),
            "no_buyer_messages": sum(row.messages is not None and not row.buyer for row in section),
            "buyer_literal_hits": buyer_hits,
            "buyer_literal_share": buyer_hits / len(positive) if positive else None,
            "seller_only_literal_hits": sum(
                not any(row.target in text for text in row.buyer)
                and any(side and row.target in text for side, text in row.messages or ())
                for row in positive
            ),
            "formats": dict(Counter(format_price(row.target) for row in positive)),
        }
    return result


def evaluate(rows):
    start = time.perf_counter()
    labels = {row.chat_id: (row.vertical, row.target) for row in rows}
    if len(labels) != len(rows) or any(not row.valid for row in rows):
        raise ValueError("Некорректные строки или повторяющиеся chat_id в validation")
    extracted = {row.chat_id: list(candidates(row.buyer)) for row in rows}
    predictions = {key: predict(values) for key, values in extracted.items()}
    oracle = {key: target if target != NONE and any(
        fragment == target for fragment, _, _ in extracted[key]
    ) else NONE for key, (_, target) in labels.items()}
    oracle_scores = metric(labels, oracle)
    coverage = {name: score["C"] / score["T"] if score["T"] else 0
                for name, score in oracle_scores["verticals"].items()}
    totals = oracle_scores["verticals"].values()
    total_positive = sum(score["T"] for score in totals)
    diagnostics = Counter()
    for key, (_, target) in labels.items():
        if target == NONE or predictions[key] == target:
            continue
        hits = [keep for fragment, _, keep in extracted[key] if fragment == target]
        diagnostics["wrong_selection" if any(hits) else "filtered" if hits else "missing_candidate"] += 1
    return {"baseline": metric(labels, predictions), "oracle": oracle_scores,
            "coverage": coverage,
            "coverage_all": sum(score["C"] for score in totals) / total_positive if total_positive else 0,
            "positive_error_counts": dict(diagnostics), "seconds": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR / "stage1")
    args = parser.parse_args()
    datasets = {}
    audit = {}
    for name in ("train", "val", "test"):
        datasets[name], audit[name] = read_split(args.data, name)
    train, val, test = (datasets[name] for name in ("train", "val", "test"))
    parts, removed = split_train(train, val)
    report = {
        "audit": audit, "overlap": {"train_val": overlap(train, val),
                                    "train_test": overlap(train, test), "val_test": overlap(val, test)},
        "eda": {"train": eda(train), "val": eda(val)},
        "split": {"seed": SEED, "removed": removed, "sizes": {k: len(v) for k, v in parts.items()},
                  "verticals": {name: dict(Counter(train[i].vertical for i in indices))
                                for name, indices in parts.items()}},
        "evaluation": evaluate(val),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("report", report), ("train_split", {
        "seed": SEED, "train_sha256": hashlib.sha256((args.data / "train.csv").read_bytes()).hexdigest(),
        **parts,
    })):
        (args.output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split": report["split"], "evaluation": report["evaluation"]}, indent=2))


if __name__ == "__main__":
    main()
