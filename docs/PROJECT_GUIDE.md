# Руководство по проекту

Команды выполняются из корня проекта в PowerShell. [Установка и запуск](../README.md#запуск-в-windows)

## Инференс

Для Experiment 5 нужны пять локальных файлов по путям относительно корня.

```text
data/test.csv
artifacts/stage4/BEST.joblib
artifacts/stage4/frozen_config.json
artifacts/production/transport_top2/experiment-05-model-v1/manifest.json
artifacts/production/transport_top2/experiment-05-model-v1/reranker.joblib
```

Для BEST достаточно первых трёх файлов. Сохраните исходные байты весов, манифеста, конфигурации и модулей, проверяемых по SHA‑256. Правила окончаний строк заданы в `.gitattributes`. Загружайте только доверенные локальные веса.

## Validation

Notebook 03 пересчитывает официальные метрики **по сохранённым прогнозам** и проверяет их контрольные суммы. Для запуска нужны модели из раздела «Инференс», `data/val.csv`, файлы `splits.json` и `validation.json` из `artifacts/stage4/`, а также `training_summary.json` из каталога модели Experiment 5. В его подкаталоге `validation/official-v1/` нужны `best.csv`, `best_transport_top2.csv`, `prediction_manifest.json` и `metrics.json`.

Полный CLI официальной оценки заново фиксирует прогнозы и проверяет происхождение обучающих входов. Для него нужен полный комплект исходного проекта, включая исторический preflight, `fit_pairs.csv` и Git-историю для фиксации ревизии. Для повторного скоринга уже выпущенного прогона нужен также его `frozen_evaluation.json`.

## Обучение

В репозитории есть код обучения. Готовые модели размещаются локально по путям из раздела «Инференс». Полный повтор fit Experiment 5 выполняется с комплектом исходного проекта. Он включает `data/train.csv`, фиксированные экспорты Stage 2, внешние OOF-оценки BEST, конфигурацию и манифесты исторического прогона, `preflight.json` и Git-ревизию. При проверке существующего обученного прогона CLI сверяет также `fit_pairs.csv`. Инференс и пересчёт сохранённой validation воспроизводятся после добавления соответствующих локальных файлов.

## Ноутбуки

Откройте ноутбук в VS Code с поддержкой Jupyter или в существующем интерфейсе Jupyter. Выберите ядро `.venv/Scripts/python.exe`. Рабочий каталог ядра может быть корнем проекта или каталогом `notebooks/`.

| Ноутбук | Содержание и дополнительные входы |
|---|---|
| `01_data_exploration.ipynb` | Структура и качество данных. Нужен `data/train.csv`. |
| `02_candidate_generation.ipynb` | Генерация ценовых фрагментов и оценка покрытия. Нужен `data/train.csv`. |
| `03_modeling_and_validation.ipynb` | BEST, Transport Top‑2 и официальный пересчёт метрик. См. раздел «Validation». |
| `04_final_submission.ipynb` | Финальный инференс и побайтовая проверка. Нужны комплект инференса и корневые эталоны `answer.csv` и `answer_experiment05.csv`. |

Данные, артефакты, эталоны и генерируемые сабмиты покрыты `.gitignore`.
