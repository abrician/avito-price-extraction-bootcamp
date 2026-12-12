# Avito Price Extraction

Модель извлекает максимальную цену, которую покупатель предложил продавцу или назвал приемлемой. Ответом служит точный фрагмент сообщения или `NONE`. Финальная конфигурация Experiment 5 объединяет BEST Stage 4.2 и Transport Top‑2. [Условие задачи](docs/TASK.md) · [Результаты оценки](docs/FINAL_REPORT.md)

## Запуск в Windows

Установите 64-разрядный Python 3.12. Проверенное окружение использует Python 3.12.12. Откройте PowerShell в корне проекта и создайте окружение.

```powershell
py -3.12 -m venv .venv
```

Если `py` недоступен, выполните ту же команду с полным путём к установленному `python.exe` версии 3.12.

```powershell
& 'C:/path/to/Python312/python.exe' -m venv .venv
```

Установите зависимости и проверьте окружение.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

Разместите пять файлов из [комплекта инференса](docs/PROJECT_GUIDE.md#инференс) и запустите финальную модель.

```powershell
.\.venv\Scripts\python.exe scripts/generate_submission.py --transport-top2
```

Результат записывается в `submission_reproduced/answer.csv`. Для запуска BEST уберите `--transport-top2`. В этом режиме результат записывается в `submission_best/answer.csv`.
