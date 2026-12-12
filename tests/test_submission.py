import csv
import json

import pytest

from avito_price_extraction.models.inference import generate_submission, verify_submission
from avito_price_extraction.paths import ARTIFACTS_DIR


@pytest.fixture
def source(tmp_path):
    source = tmp_path / "input.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("chat_id", "vertical", "payload"))
        for chat_id, seller in (("007", False), ("0008", True)):
            payload = [{"side": seller, "text": "За 10–12,5К заберу?"}]
            writer.writerow((chat_id, "Goods", json.dumps(payload, ensure_ascii=False)))
    return source


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "stage4/BEST.joblib").exists(),
    reason="Для сквозной проверки нужен локальный артефакт BEST",
)
def test_frozen_submission(source, tmp_path):
    destination = tmp_path / "answer.csv"
    assert generate_submission(source, destination) == 2
    assert destination.read_text(encoding="utf-8").splitlines() == [
        "chat_id,target_price", '007,"10–12,5К"', "0008,NONE",
    ]


@pytest.mark.parametrize("rows", [
    "007,NONE\n",                       # пропущен диалог
    "0008,NONE\n007,NONE\n",            # переставлены строки
    "7,NONE\n0008,NONE\n",               # потеряны ведущие нули
    "007,\n0008,NONE\n",                 # пустое предсказание
    '007,NONE\n0008,"12,5К"\n',          # цена только из сообщения продавца
])
def test_csv_contract_rejects_invalid_answers(source, tmp_path, rows):
    output = tmp_path / "answer.csv"
    output.write_text("chat_id,target_price\n" + rows, encoding="utf-8")
    with pytest.raises(ValueError):
        verify_submission(source, output)
