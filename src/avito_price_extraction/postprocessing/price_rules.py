"""Локальная проверка правил поверх замороженных оценок кандидатов."""

import argparse
import re
import time
from pathlib import Path

import joblib

from avito_price_extraction import NONE
from avito_price_extraction.extraction import candidate_generator as generator
from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.models import inference, model_experiments as experiments
from avito_price_extraction.paths import ARTIFACTS_DIR, DATA_DIR


BUY_PREFIX = re.compile(r"\s*за\s+", re.I)
BUY_SUFFIX = re.compile(r"\s+(?:заберу|возьму|куплю)[.!?\s]*", re.I)
ANCILLARY_PREFIX = re.compile(
    r"(?:^|[;.!?,\n])\s*(?:(?:доставка|скидка|доплата)\s*(?:за|на|в|[:=])?"
    r"|при обмене\s+доплачу|пробег\s*[:=]?)\s*$", re.I,
)
ANCILLARY_SUFFIX = re.compile(r"\s*(?:[кk]м\s*)?(?:$|[;.!?,\n](?!\d))", re.I)


def upper_bound(candidate, candidates):
    """Возвращает точный срез правой границы явно предложенного диапазона."""
    if (candidate.source != "composite" or not candidate.range_lower
            or candidate.excluded_context or not (candidate.left_offer or candidate.right_offer)):
        return candidate.text
    left = generator.NUMERIC.match(candidate.text)
    separator = generator.RANGE.match(candidate.text, left.end()) if left else None
    right = generator.NUMERIC.fullmatch(candidate.text, separator.end()) if separator else None
    if right is None or candidate.value is None or candidate.left_context.rstrip().endswith(("₽", "$", "€")):
        return candidate.text
    # У левой границы может быть пропущена общая единица. Явные единицы
    # слева должны буквально совпадать с единицами справа.
    left_suffix = left[0][len(left["number"]):].strip().casefold()
    right_suffix = right[0][len(right["number"]):].strip().casefold()
    left_value, left_ambiguous = generator.parse_number(left["number"])
    right_value, right_ambiguous = generator.parse_number(right["number"])
    if ((left_suffix and left_suffix != right_suffix) or left_ambiguous or right_ambiguous
            or left_value >= right_value or (not right_suffix and left_value < 1000)):
        return candidate.text
    return next((other.text for other in candidates
                 if other.message_index == candidate.message_index and other.range_upper
                 and other.start == candidate.start + right.start() and other.end == candidate.end),
                candidate.text)


def range_answers(dialogues, tops, predictions):
    return [upper_bound(top, dialogue.candidates) if prediction != NONE else prediction
            for dialogue, (top, _), prediction in zip(dialogues, tops, predictions, strict=True)]


def explicit_offer(candidate):
    """Сумма из короткой реплики вида «За … заберу» с единицей сравнения."""
    if (candidate.start != len(candidate.left_context)
            or not BUY_PREFIX.fullmatch(candidate.left_context)
            or not BUY_SUFFIX.fullmatch(candidate.right_context)):
        return None
    match = generator.NUMERIC.fullmatch(candidate.text)
    if match is None or candidate.value is None or candidate.value <= 0:
        return None
    currency = features.explicit_amount(candidate)
    if currency is not None:
        return currency
    if candidate.text[len(match["number"]):].strip():
        return None
    return "bare", candidate.value


def highest_explicit_offer(top, accepted):
    reference = explicit_offer(top)
    if reference is None:
        return top.text
    offers = [(candidate, amount) for candidate in accepted
              if (amount := explicit_offer(candidate)) is not None]
    if any(unit != reference[0] for _, (unit, _) in offers):
        return top.text
    highest, _ = max(offers, key=lambda item: item[1][1])
    return highest.text


def ancillary(candidate):
    """Распознаёт отдельную сумму доставки, скидки, доплаты или пробега."""
    return bool(ANCILLARY_PREFIX.search(candidate.left_context)
                and ANCILLARY_SUFFIX.match(candidate.right_context))


def answer_variants(dialogue, scores, threshold):
    ranked = sorted(zip(dialogue.candidates, scores, strict=True),
                    key=lambda item: item[1], reverse=True)
    accepted = [candidate for candidate, score in ranked if score > threshold]
    if not accepted:
        return dict.fromkeys(("original", "range", "maximum", "ancillary"), NONE)
    top = accepted[0]
    return {
        "original": top.text,
        "range": upper_bound(top, dialogue.candidates),
        "maximum": highest_explicit_offer(top, accepted),
        "ancillary": next((candidate.text for candidate in accepted if not ancillary(candidate)), NONE),
    }


def evaluate():
    """Сравнивает правила на старом dev с моделями, обученными на старом fit."""
    started = time.perf_counter()
    parts, integrity = experiments.read_fit_dev(DATA_DIR, ARTIFACTS_DIR / "stage2",
                                       ARTIFACTS_DIR / "stage1/train_split.json")
    dev = parts["dev"]
    directory = ARTIFACTS_DIR / "stage3"
    bundle = joblib.load(directory / "experiments.joblib")
    frozen = experiments.read_json(directory / "frozen_config.json")
    if frozen != {"experiments": bundle["frozen"], "selected": bundle["selected"]}:
        raise ValueError("Артефакты Stage 3 не совпадают с замороженной конфигурацией")
    report = {
        "integrity": integrity, "coverage": experiments.partition_stats(dev), "models": {},
        "dialogues_with_safe_range_candidate": sum(
            any(upper_bound(candidate, dialogue.candidates) != candidate.text
                for candidate in dialogue.candidates) for dialogue in dev.dialogues
        ),
        "dialogues_with_ancillary_candidate": sum(
            any(ancillary(candidate) for candidate in dialogue.candidates) for dialogue in dev.dialogues
        ),
    }
    for alias in ("BEST", "SIMPLE"):
        start = time.perf_counter()
        model = experiments.frozen_model(bundle, frozen["selected"][alias])
        blocks = features.transform_blocks(dev.dialogues, model["encoders"])
        scores = model["classifier"].predict_proba(features.combine_blocks(blocks, model["blocks"]))[:, 1]
        predictions = {name: [] for name in ("original", "range", "maximum", "ancillary")}
        offset = 0
        for dialogue in dev.dialogues:
            end = offset + len(dialogue.candidates)
            for name, value in answer_variants(dialogue, scores[offset:end], model["threshold"]).items():
                predictions[name].append(value)
            offset = end
        control = predictions["original"]
        rows = {}
        for name, answers in predictions.items():
            transitions = dict.fromkeys(("changed", "fixed", "lost", "still_wrong"), 0)
            for old, new, target in zip(control, answers, dev.targets, strict=True):
                if old != new:
                    transitions["changed"] += 1
                    transitions["fixed" if new == target else "lost" if old == target else "still_wrong"] += 1
            rows[name] = {"metrics": experiments.official_metric(dev, answers), **transitions}
        report["models"][alias] = {"threshold": model["threshold"], "config": model["config"],
                                    "seconds": time.perf_counter() - start, "variants": rows}
    report["seconds"] = time.perf_counter() - started
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("--report", type=Path, required=True)
    predict = commands.add_parser("predict-upper")
    predict.add_argument("--models", type=Path, default=ARTIFACTS_DIR / "stage4")
    predict.add_argument("--model", choices=("BEST", "SIMPLE"), default="BEST")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "check":
        experiments.write_json(args.report, evaluate())
    else:
        model = inference.load_frozen(args.models, args.model)
        inference.predict_csv(args.input, args.predictions, model, answer_prices=range_answers)


if __name__ == "__main__":
    main()
