# Лабораторная работа №5 — обнаружение аномалий в телеметрии OPS-SAT

Каноническая, самодостаточная версия лабораторной работы: код, данные,
замороженные артефакты, отчёты и проверка воспроизводимости в одной директории.
Версия зафиксирована по состоянию Stage J (Architecture Benchmark v1.1) и не
предполагает новых экспериментов.

- **Задача:** по сегменту телеметрии спутника OPS-SAT определить, является ли он
  аномальным, без использования разметки при обучении.
- **Данные:** OPS-SAT Anomaly Detection Dataset (KP Labs), 2 123 сегмента,
  303 493 временные точки, 9 каналов.
- **Модели:** 13 вариантов автоэнкодеров (AE/VAE) × seeds 42/123/456 = 39 запусков
  и 16 baseline-моделей; всего 55 кандидатов.
- **Итог по критериям:** `A7-L4__s123` (VAE, латент 4, seed 123) — лучший по
  F1@q0.98: **0.670**, recall **0.504**, precision **1.000**, FPR **0.000**;
  `A2__s42` — лидер по PR-AUC/ROC-AUC; `A4` — лидер по stability;
  единого победителя нет.

## Главный результат

Рабочая точка q0.98, замороженный срез из 254 сегментов (119 нормальных +
135 аномальных):

| Кандидат | Роль | F1 | Recall | Precision | FPR | PR-AUC | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|
| **A7-L4__s123** | лучший по F1@q0.98 | **0.670** | **0.504** | **1.000** | **0.000** | 0.859 | 0.800 |
| A2__s42 | лидер ранжирования | 0.235 | 0.133 | 1.000 | 0.000 | **0.909** | **0.886** |
| A4__s42 | лидер стабильности (0.896 ± 0.005) | 0.448 | 0.289 | 1.000 | 0.000 | 0.896 | 0.860 |
| B4-lof35 | лучший baseline по F1 | 0.319 | 0.193 | 0.929 | 0.017 | 0.790 | 0.715 |
| B4-lof10 | лучший baseline по PR-AUC | 0.255 | 0.148 | 0.909 | 0.017 | 0.814 | 0.767 |
| B1-pca12 | лучший baseline по ROC-AUC | 0.099 | 0.052 | 1.000 | 0.000 | 0.809 | 0.821 |

Матрица ошибок `A7-L4__s123` при пороге q0.98 = 6.467858155:

| | прогноз «аномалия» | прогноз «норма» |
|---|---:|---:|
| **аномалия** | TP 68 | FN 67 |
| **норма** | FP 0 | TN 119 |



## Структура

```
lab5-opssat/
├── README.md                     этот файл
├── requirements.txt              зафиксированное окружение Stage J
├── verify_artifacts.py           проверка целостности без обучения
├── .gitignore
├── data/raw/                     датасет OPS-SAT (6 файлов, 18.6 MB) + MIT LICENSE
├── json/
│   ├── round_j_architecture_benchmark/   Stage J: скрипты, артефакты, checkpoints
│   ├── round_j_final/                    финальные аудиты и сводки
│   ├── round_i_u_eval/                   входной срез Stage J
│   ├── opssat_ad_ae_improvement/         контракт и split Stage B
│   ├── opssat_ad_ae_optimization_v3/     Stage F/G/I-U: признаки, отбор, кандидаты
│   └── arch_audit/                       аудит архитектур
├── reports/                      плоский каталог отчётов
│   ├── 5 lab.html                итоговый отчёт
│   ├── 5 lab_codecore.html       версия с кодом
│   ├── 5 lab.txt / 5 lab_codecore.txt   текстовые версии
│   └── figures/                  16 рисунков
├── scripts/                      Stage F/G/H/I-U/R и построение аудитов
├── src/                          исторические модули лабораторной
├── tests/                        модульные тесты (см. раздел «Тесты»)
```


## Данные

Датасет уже включён в `data/raw/`, скачивать ничего не нужно.

| Файл | Размер | Назначение |
|---|---:|---|
| `dataset.csv` | 507 550 B | 2 123 сегмента × 23 колонки: метка, канал, 18 признаков CFG00/F0 |
| `segments.csv` | 18 987 091 B | 303 493 сырые точки: канал, время, значение, метка, сегмент |
| `LICENSE` | 1 091 B | MIT License for OPS-SAT Dataset, © 2024 KP Labs |
| `dataset_generator.ipynb` | 8 089 B | ноутбук KP Labs: как собран датасет |
| `modeling_examples.ipynb` | 7 174 B | примеры моделирования KP Labs |
| `requirements-dataset.txt` | 169 B | окружение ноутбуков KP Labs (не окружение Stage J) |

Контрольные суммы:

- `dataset.csv` — `B524177DA6F516D5C9F63C7ACBC385341F0AD42046EF20C1BED2D25E51B98F02`
- `segments.csv` — `D5201E9E751EB2A53A0FF7C11567DC4239F594EA4B479B2AA66FE67DDCBCB9BA`
- `LICENSE` — `76D2FF9834ED2BB1356D9F7EB303C289817374BB1D5BBE5AF86817E73E0F47D2`

Подробное описание схемы, разметки и происхождения — `README.md`, раздел «Данные».

## Установка

Нужен Python **3.13** (проверено на CPython 3.13.15, Windows 11, x86-64).
Stage J работает на CPU; GPU не требуется и не используется.

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` фиксирует точные версии. Для macOS замените
`torch==2.15.0+cpu` на `torch==2.15.0`: CPU-колесо там публикуется в PyPI.

## Проверка без обучения

```powershell
python verify_artifacts.py
```

Скрипт ничего не пишет и не обучает. Он проверяет:

2. строки, колонки и баланс классов датасета;
3. замороженный split и хэш идентификаторов evaluation-среза;
4. кэш признаков (1 389 × 65) и fitted scaler (18 признаков, 1 014 сегментов);
5. загрузку всех 39 checkpoints и совпадение хэша scaler;
6. headline-метрики и матрицу ошибок, пересчитанную из сохранённых предсказаний;
7. наличие отчётов и рисунков, отсутствие внешних ссылок в HTML;
8. отсутствие абсолютных путей исходной машины в коде;
9. отсутствие окружений, кэшей и архивов.

Ожидаемый результат:

```
SUMMARY: PASS (9 of 9 checks passed)
```

## Полное воспроизведение Stage J

```powershell
python scripts/reproduce_stage_j.py
```

Скрипт копирует `data/`, `json/` и `reports/` в
`_reproduction/stage_j_<timestamp>/` и запускает там
`python stage_j_run.py all`. Канонические артефакты не перезаписываются.
Ожидаемое время — 3–5 минут на современном CPU (обучение 39 AE — основная
часть).

После запуска скрипт сравнивает свежие артефакты с каноническими:

- 14 JSON-файлов — полное совпадение после исключения только временных полей
  (`created_at_utc`, `labels_loaded_at`, `runtime_sec` и т.п.);
- `evaluation_predictions.csv` и `evaluation_scores.csv` — побайтное совпадение
  (при различии допускается расхождение score не более `1e-9`).

Ожидаемый результат:

```
SUMMARY: PASS - reproduced metrics match the canonical artifacts
```

Отдельные стадии можно запускать вручную из
`json/round_j_architecture_benchmark/`:

```powershell
python stage_j_run.py audit
python stage_j_run.py train
python stage_j_run.py baselines
python stage_j_run.py calibrate
python stage_j_run.py freeze
python stage_j_run.py evaluate
python stage_j_run.py report
```

**Не запускайте стадии в канонической директории.** Они пишут в
`json/round_j_architecture_benchmark/` и перезапишут исторические артефакты.
Для ручных запусков используйте копию, как это делает `reproduce_stage_j.py`.

## Что именно зафиксировано

| Параметр | Значение |
|---|---|
| Stage | `Stage-J-Architecture-Benchmark-v1.1` |
| Вердикт | PASS, blockers = [] |
| `comparable_to_lab5` | **false** |
| Train (только нормальные) | 1 014 сегментов |
| Калибровка (нормальные) | 121 сегмент |
| Evaluation | 254 сегмента: 119 нормальных + 135 аномальных |
| Holdout | 392 сегмента, не используется |
| Признаки | CFG00/F0, 18 segment-level признаков |
| AE-варианты / запуски | 13 / 39 |
| Baselines | 16 |
| Кандидаты | 55 |
| Основной порог | q0.98 по нормальной калибровке, `score > threshold` |
| Определённость | `torch.use_deterministic_algorithms(True)`, 1 поток |
| Seeds | 42 / 123 / 456; bootstrap 42, 1 000 повторов |

Исторические артефакты при прогоне не менялись: `historical_artifacts_unchanged =
true`, 22 516 файлов до/после, 0 изменений
(`json/round_j_architecture_benchmark/reproducibility_report.json`).

## Тесты

```powershell
python -m pytest tests -q
```

Ожидаемый результат: `32 passed, 4 skipped`. Часть тестов ранних раундов
(D/E/F/G1) сохранена для аудита, но исключена из сбора через
`tests/conftest.py`: их артефакты не входят в каноническую версию Lab 5.
Stage J проверяется скриптами `verify_artifacts.py` и
`scripts/reproduce_stage_j.py`.

## Документация

- `LICENSE_NOTES.md` — статус лицензий на данные и код.
- `reports/5 lab.html` — итоговый отчёт.
- `reports/5 lab_codecore.html` — версия с кодом.

## Ограничения


- F1 `A7-L4` по seeds: **0.531 ± 0.194**. Значение 0.670 — результат конкретного
  запуска, а не свойство архитектуры.
- Bootstrap-интервалы условные и оптимистичные: независимость сегментов не
  подтверждена; для ROC-AUC интервалов нет.
- `CADC0886` и `CADC0890` содержат только аномальные сегменты.
- Датасет размечен на уровне сегментов; onset/offset внутри сегмента нет,
  поэтому point/event-метрики ограничены.
- `comparable_to_lab5 = false`: результаты нельзя напрямую сравнивать с
  метриками лабораторных 1–4.

## Лицензия и Git

- Данные: **MIT License for OPS-SAT Dataset**, © 2024 KP Labs; текст —
  `data/raw/LICENSE`.
- Код лабораторной: отдельная лицензия не установлена. Не предполагайте права
  на распространение кода без разрешения автора; см. `LICENSE_NOTES.md`.
- Публикационный снимок без истории Git; исходный репозиторий имел remote
  `https://github.com/chedarr/1.git`.
- Все файлы меньше 100 MiB; самый большой — `training_runs.json` (22.4 MiB),
  поэтому Git LFS не требуется. Если репозиторий будет публичным, проверьте
  политику GitHub для файлов >50 MiB.
- `.gitignore` исключает окружения, кэши, архивы и `_reproduction/`.
