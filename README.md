# Labs Repo

Учебные лабораторные работы 1–6: исходники, тесты, self-contained HTML-отчёты и Streamlit-дашборд.

## Состав

| Lab | Папка | Отчёт с кодом | Ликбез |
|---|---|---|---|
| 1. Battery | `lab1-battery/` | [lab1_battery_codecore.html](lab1-battery/reports/lab1_battery_codecore.html) | [likbez](<Итоговые отчёты/lab1_battery_likbez.html>) |
| 2. Satellite / adapt | `lab2-adapt/` | [lab2_adapt_codecore.html](lab2-adapt/reports/lab2_adapt_codecore.html) | [likbez](<Итоговые отчёты/lab2_adapt_likbez.html>) |
| 3. EuroSat | `lab3-eurosat/` | [lab3_eurosat_codecore.html](lab3-eurosat/reports/lab3_eurosat_codecore.html) | [likbez](<Итоговые отчёты/lab3_eurosat_likbez.html>) |
| 4. GOCE | `lab4-goce/` | [lab4_goce_codecore.html](lab4-goce/reports/lab4_goce_codecore.html) | [likbez](<Итоговые отчёты/lab4_goce_likbez.html>) |
| 5. OPSSAT-AD | `lab5-opssat/` | [5 lab_codecore.html](lab5-opssat/reports/5%20lab_codecore.html) | [likbez](<Итоговые отчёты/lab5_opssat_ad_likbez.html>) |
| 6. Dashboard | `lab6-dashboard/` | [lab6_dashboard_codecore.html](lab6-dashboard/reports/lab6_dashboard_codecore.html) | — |

Сводная навигация: [Итоговые отчёты](<Итоговые отчёты/index.html>).
Лицензии и условия распространения: [LICENSE_NOTES.md](LICENSE_NOTES.md).

## Ноутбуки

Полные self-contained ноутбуки с кодом, таблицами и встроенными изображениями:

- [Lab 1. Battery](Notebooks/lab1_battery_report.ipynb)
- [Lab 2. ADAPT](Notebooks/lab2_adapt_report.ipynb)
- [Lab 3. EuroSAT](Notebooks/lab3_eurosat_report.ipynb)
- [Lab 4. GOCE](Notebooks/lab4_goce_report.ipynb)
- [Lab 5. OPSSAT-AD](Notebooks/lab5_opssat_report.ipynb)
- [Lab 6. Dashboard](Notebooks/lab6_dashboard.ipynb)

## Презентация

- [Презентация_Лабораторные 1-6_v20.pptx](<Презентация(измените хоть немного перед сдачей)/Презентация_Лабораторные 1-6_v20.pptx>) — презентация по лабораторным работам 1–6.

## Проверка

Тесты запускаются внутри соответствующей лаборатории:

```bash
cd lab1-battery && python -m pytest tests -q
cd lab2-adapt && python -m pytest tests -q
cd lab3-eurosat && python -m pytest tests -q
cd lab4-goce && python -m pytest tests -q
cd lab5-opssat && python verify_artifacts.py && python -m pytest tests -q
```

Политика данных:

- **Lab 1, 2:** исходные данные включены в `data/raw/`. В `data/raw/README.md`
  зафиксированы источник, состав, контрольные суммы и команды локального
  воспроизведения.
- **Lab 3:** распакованный EuroSAT RGB включён в `data/raw/`; TFDS-кэш не включён.
- **Lab 4:** `data/raw/goce/` не включён: источник, лицензия и контрольные суммы
  в исходном пакете не указаны, распространение не подтверждено.
  См. `lab4-goce/data/raw/README.md`.
- **Lab 5:** полный OPSSAT-AD пакет включён — `data/raw/` (18.6 МБ),
  `json/` (55.8 МБ) и checkpoints. Отдельная загрузка не нужна.
- Служебные архивы (`.7z`), кэши, `.venv`, `__pycache__` и временные файлы
  в снимок не включены.
