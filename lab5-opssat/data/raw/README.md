# Сырые данные — Lab 5 (OPSSAT-AD)

**Статус:** данные включены в публикационный снимок. Источник — OPS-SAT
Anomaly Detection Dataset (OPSSAT-AD).

## Источник

OPS-SAT Anomaly Detection Dataset (OPSSAT-AD), подготовленный KP Labs.
Телеметрия OPS-SAT (ESA, 3U CubeSat), период 2022-01-04 — 2022-06-02.

- Лицензия: MIT License for OPS-SAT Dataset, © 2024 KP Labs;
  полный текст — `data/raw/LICENSE`.
- Описание датасета, признаки, split и ограничения — в `README.md` (раздел «Данные»).

## Состав и контрольные суммы

| Файл | Байт | SHA-256 |
|---|---:|---|
| `dataset.csv` | 507 550 | `B524177DA6F516D5C9F63C7ACBC385341F0AD42046EF20C1BED2D25E51B98F02` |
| `dataset_generator.ipynb` | 8 089 | `409047FC42FBC415B7B16C85E24773127D1266E5034AE5BE47B69D5323B120E2` |
| `LICENSE` | 1 091 | `76D2FF9834ED2BB1356D9F7EB303C289817374BB1D5BBE5AF86817E73E0F47D2` |
| `modeling_examples.ipynb` | 7 174 | `224F8A73561C25E421F1EB72B84A850118002EECF278642C690E8B4FCE2D4FAA` |
| `requirements-dataset.txt` | 169 | `FD06761596B7271F90CB7183CED57B96884D02AE74195B71DBE26B683A19AAAF` |
| `segments.csv` | 18 987 091 | `D5201E9E751EB2A53A0FF7C11567DC4239F594EA4B479B2AA66FE67DDCBCB9BA` |

## Воспроизведение

```powershell
python verify_artifacts.py
python -m pytest -q
python scripts/reproduce_stage_j.py
```

`reproduce_stage_j.py` читает `data/` и `json/`, воспроизводит Stage J на
сохранённых артефактах и сверяет JSON/CSV; повторное обучение не требуется.

## Примечания

- Исходные файлы датасета включены в снимок; отдельная загрузка не нужна.
- ??????????? ????? ????? ??????????? ? `README.md` (?????? ????????).
