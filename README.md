# Avito Price Extraction

Experiment 5 извлекает максимальную приемлемую для покупателя цену в исходном написании или возвращает `NONE`. BEST ранжирует кандидатов по контексту, а Transport Top‑2 уточняет выбор между двумя предложениями. [Условие](docs/TASK.md) · [Выбор модели, пример ошибки и оценка](docs/FINAL_REPORT.md) · [Входы для ноутбуков](docs/PROJECT_GUIDE.md)

## Запуск в Windows

### 1. Клонирование и установка

Нужны Git, PowerShell и 64-разрядный Python 3.12 (проверено на 3.12.12). Используйте Git для клонирования. При выгрузке он применяет правила окончаний строк из `.gitattributes`, от которых зависит проверка SHA‑256 исходников модели.

Воспроизводимость проверена на теге [`v1.0.0`](https://github.com/abrician/avito-price-extraction-bootcamp/releases/tag/v1.0.0).

```powershell
git clone https://github.com/abrician/avito-price-extraction-bootcamp.git
cd avito-price-extraction-bootcamp
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Если команда `py` недоступна, создайте окружение через `& 'C:/path/to/Python312/python.exe' -m venv .venv`, подставив путь к своему Python. Все дальнейшие команды выполняйте из корня клона.

### 2. Исходные данные Stepik

На странице задания Avito DS Bootcamp в Stepik откройте раздел **«Входные данные»**. Сразу под описаниями трёх CSV нажмите **«Скачать архив с данными»**. Создайте папку командой `New-Item -ItemType Directory -Force data` и распакуйте в неё файлы без дополнительного уровня каталогов. Сохраните исходные имена и кодировку UTF‑8.

| Путь | Назначение |
|---|---|
| `data/test.csv` | Единственный CSV для генерации ответа |
| `data/train.csv` | Исследование данных и кандидатов в ноутбуках 01 и 02 |
| `data/val.csv` | Оценка качества в ноутбуке 03 с дополнительными артефактами |

### 3. Модели

В [GitHub Releases](https://github.com/abrician/avito-price-extraction-bootcamp/releases) найдите выпуск Experiment 5. В разделе **Assets** скачайте `experiment-05-models.zip` (4 151 488 байт) и `SHA256SUMS` в корень клона. В ZIP четыре файла. Распакуйте их с сохранением путей после проверки архива.

```powershell
$zip = '.\experiment-05-models.zip'
$expected = '5ea7c60fc65dc377cd125f3bf51525016540493445352ebbf5f50a3d1ea53986'
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected) { throw 'ZIP SHA-256 mismatch' }
Expand-Archive -LiteralPath $zip -DestinationPath .
Get-Content .\SHA256SUMS | ForEach-Object {
    $hash, $path = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $hash) { throw "SHA-256 mismatch: $path" }
}
```

Два файла должны оказаться в `artifacts/stage4/`, ещё два в `artifacts/production/transport_top2/experiment-05-model-v1/`. [Полные пути](docs/PROJECT_GUIDE.md#инференс)

### 4. Генерация и проверка

После распаковки моделей запустите полный набор тестов. Сквозной тест использует `BEST.joblib` из релиза.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

```powershell
.\.venv\Scripts\python.exe scripts/generate_submission.py --transport-top2
if ($LASTEXITCODE -ne 0) { throw 'Inference failed' }
Get-Content .\submission_reproduced\answer.csv -TotalCount 1
(Import-Csv .\submission_reproduced\answer.csv).Count
Get-FileHash .\data\test.csv, .\submission_reproduced\answer.csv -Algorithm SHA256 | Format-List
```

Загрузите в Stepik **`submission_reproduced/answer.csv`**. Повторный запуск заменяет этот файл. Скрипт проверяет заголовок `chat_id,target_price`, соответствие строк исходному test и буквальное вхождение каждой выданной цены в реплику покупателя. При отсутствии цены ожидается `NONE`.

Для исходного индивидуального набора получено 3 349 строк данных. Сравните SHA‑256 без учёта регистра.

| Файл | SHA‑256 |
|---|---|
| `data/test.csv` | `65e360217585efa520e1ac7959b6d2a3fab107ea40c38950f76c11f5089b3d4c` |
| `submission_reproduced/answer.csv` | `769fc5f9c2a2fa71b6f753db0a5ac783e458bbc5f6c05baa377f4dbafc5a952e` |

При другом хеше test сначала проверьте состав набора, порядок строк и окончания строк. Для другого индивидуального набора ориентируйтесь на его идентификаторы и число записей. Сравнение хешей проверяет побайтовое совпадение, качество оценивается по разметке.

Для запуска только BEST уберите `--transport-top2`. Результат попадёт в `submission_best/answer.csv`.

## Проверка качества до отправки

Порог BEST подобран на OOF-прогнозах групповой кросс-валидации train. На официальной validation добавление Transport Top‑2 повысило Macro-F1 с 0,767675 до 0,772424. [Подробности и ограничения оценки](docs/FINAL_REPORT.md)
