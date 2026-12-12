"""Загрузка замороженной модели, выбор фрагмента и пакетный инференс."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from avito_price_extraction import NONE
from avito_price_extraction.data.dialogue_data import parse_payload
from avito_price_extraction.features import candidate_features as features
from avito_price_extraction.paths import ARTIFACTS_DIR


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_frozen(output, name):
    spec = json.loads((output / "frozen_config.json").read_text(encoding="utf-8"))["models"][name]
    path = output / f"{name}.joblib"
    if digest(path) != spec["sha256"]:
        raise ValueError("Модель отличается от замороженного артефакта")
    model = joblib.load(path)
    if (model["thresholds"] != spec["thresholds"]
            or dict(model["config"], blocks=list(model["config"]["blocks"])) != spec["config"]):
        raise ValueError("Параметры модели расходятся с замороженной конфигурацией")
    return model


def top_scores(dialogues, model):
    if not any(dl.candidates for dl in dialogues):
        return [(None, 0.0)] * len(dialogues)
    blocks = features.transform_blocks(dialogues, model["encoders"])
    scores = model["classifier"].predict_proba(features.combine_blocks(blocks, model["blocks"]))[:, 1]
    return features.top_candidates(dialogues, scores)


def answers(dialogues, scores, thresholds):
    return [c.text if c is not None and score > thresholds[dl.vertical] else NONE
            for dl, (c, score) in zip(dialogues, scores, strict=True)]


def read_dialogues(source):
    ids, dialogues = [], []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ids.append(row["chat_id"])
            dialogues.append(features.Dialogue.from_messages(parse_payload(row["payload"]), row["vertical"]))
    if len(ids) != len(set(ids)) or any(not item or not item.strip() for item in ids):
        raise ValueError("Ожидались уникальные непустые идентификаторы")
    return ids, dialogues


def write_predictions(destination, ids, predictions):
    with destination.open("x", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(("chat_id", "target_price"))
        out.writerows(zip(ids, predictions, strict=True))


def predict_csv(source, destination, model, *, answer_prices=None):
    """Записывает одну исходную цену или NONE для каждого входного диалога."""
    ids, dialogues = read_dialogues(source)
    tops = top_scores(dialogues, model)
    predictions = answers(dialogues, tops, model["thresholds"])
    if answer_prices is not None:
        predictions = answer_prices(dialogues, tops, predictions)
    write_predictions(destination, ids, predictions)
    return len(ids)


def verify_submission(source: Path, submission: Path) -> int:
    """Сверяет порядок, уникальность ID и буквальное вхождение цены в реплику покупателя."""
    seen = set()
    with (source.open(encoding="utf-8-sig", newline="") as inputs,
          submission.open(encoding="utf-8", newline="") as outputs):
        predictions = csv.DictReader(outputs, strict=True)
        if predictions.fieldnames != ["chat_id", "target_price"]:
            raise ValueError("Неверный заголовок answer.csv")
        for row, prediction in zip(csv.DictReader(inputs), predictions, strict=True):
            chat_id = row["chat_id"]
            if not chat_id.strip() or chat_id in seen or prediction["chat_id"] != chat_id:
                raise ValueError("Нарушена уникальность или порядок идентификаторов")
            seen.add(chat_id)
            price = prediction["target_price"]
            if None in prediction or not price or not price.strip():
                raise ValueError("Неверное число полей или пустая цена")
            if price != NONE and not any(
                price in text for seller, text in parse_payload(row["payload"]) if not seller
            ):
                raise ValueError("Цена отсутствует в репликах покупателя")
    return len(seen)


def generate_submission(source: Path, destination: Path) -> int:
    model = load_frozen(ARTIFACTS_DIR / "stage4", "BEST")
    with TemporaryDirectory(dir=destination.parent) as directory:
        pending = Path(directory) / "answer.csv"
        predict_csv(source, pending, model)
        count = verify_submission(source, pending)
        pending.replace(destination)
    return count
