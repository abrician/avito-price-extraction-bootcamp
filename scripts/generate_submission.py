"""Формирует проверенный answer.csv для BEST или Experiment 5."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# Используем исходники текущего репозитория даже без editable-установки.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avito_price_extraction.models import inference
from avito_price_extraction.models.transport_top2_production import TransportTop2Inference, read_chats
from avito_price_extraction.paths import ARTIFACTS_DIR, DATA_DIR, PROJECT_ROOT


MODEL_DIR = ARTIFACTS_DIR / "production/transport_top2/experiment-05-model-v1"


def generate_experiment05(source, destination):
    model = TransportTop2Inference.load(
        transport_top2_enabled=True, require_reranker=True, artifact_dir=MODEL_DIR,
    )
    chats = read_chats(source)
    batch = model.predict(chats)
    with TemporaryDirectory(dir=destination.parent) as directory:
        pending = Path(directory) / "answer.csv"
        inference.write_predictions(
            pending, (chat.chat_id for chat in chats), (d.variant for d in batch.decisions),
        )
        count = inference.verify_submission(source, pending)
        pending.replace(destination)
    print(f"BEST Stage 4.2 + {MODEL_DIR.name}, Transport Top-2 {batch.status.mode}. "
          f"Допущено пар: {sum(d.eligible for d in batch.decisions)}, "
          f"замен: {sum(d.swapped for d in batch.decisions)}.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport-top2", action="store_true",
                        help="Включить обязательный переранжировщик Experiment 5 поверх BEST Stage 4.2")
    args = parser.parse_args()
    folder = "submission_reproduced" if args.transport_top2 else "submission_best"
    destination = PROJECT_ROOT / folder / "answer.csv"
    if destination.parent.resolve() != destination.parent:
        parser.error("Каталог результата не должен перенаправлять запись в другой каталог")
    destination.parent.mkdir(exist_ok=True)
    source = DATA_DIR / "test.csv"
    if args.transport_top2:
        count = generate_experiment05(source, destination)
    else:
        count = inference.generate_submission(source, destination)
        print("BEST Stage 4.2 без Transport Top-2.")
    print(f"Готов {destination}. Проверено строк: {count}.")
    print(f"SHA-256: {inference.digest(destination)}")


if __name__ == "__main__":
    main()
