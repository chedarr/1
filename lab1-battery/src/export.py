"""Экспорт (Лаб. №1): csv/xlsx/json таблицы признаков, отчёт по датасетам,
человекочитаемый отчёт reports/lab1_report.md (исходник HTML-отчёта).

Навигация по отчёту: 1 Титул, 2 Постановка задачи, 3 Данные, 4 Методология
(4.1 Теоретическая основа, 4.2 Признаки задач, 4.3 Пайплайн),
5 Результаты (5.1 RUL_frac, 5.2 Напряжение, 5.3 Ёмкость, 5.4 Сравнение с baseline),
6 Сравнение, 7 Анализ (7.1 RUL_frac, 7.2 Feature importance, 7.3 Корреляции,
7.4 Аномалии данных, 7.5 Сравнение с baseline), 8 Ограничения, 9 Выводы,
10 Приложение, 11 Использованные методы.

Правила содержания: логичные шаги исследования и реальные проблемы данных;
отладочные детали не включаются. Сравнение
с baseline даётся без сглаживания: MLP выигрывает только на RUL_frac, а на
задачах напряжения и ёмкости линейная регрессия лучше — это указано прямо.
"""
from __future__ import annotations

import json

import pandas as pd

from .config import (
    EXPORT_FEATURES_CSV,
    EXPORT_FEATURES_JSON,
    EXPORT_FEATURES_REPORT,
    EXPORT_FEATURES_XLSX,
    LAB1_REPORT_PATH,
    PROCESSED_DIR,
)


def export_feature_table(feat: pd.DataFrame):
    EXPORT_FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    feat.to_csv(EXPORT_FEATURES_CSV, index=False)
    with EXPORT_FEATURES_JSON.open("w", encoding="utf-8") as f:
        json.dump(feat.astype(object).where(pd.notna(feat), None).to_dict(orient="records"),
                  f, ensure_ascii=False, default=str, indent=1)
    with pd.ExcelWriter(EXPORT_FEATURES_XLSX, engine="openpyxl") as xw:
        feat.to_excel(xw, sheet_name="features", index=False)
    print(f"Экспорт таблицы признаков: csv/json/xlsx ({len(feat)} строк)")


def export_datasets_report(datasets: dict):
    """datasets: {task: {"rows": int, "batteries": list, "features": list, "target": str}}"""
    lines = ["# Сводка датасетов — Лабораторная работа №1", ""]
    for task, info in datasets.items():
        lines += [
            f"## {task}",
            f"- Строк: **{info['rows']}**",
            f"- Батарей: **{len(info['batteries'])}**",
            f"- Признаков: {len(info['features'])}",
            f"- Цель: `{info['target']}`",
            f"- Батареи: {', '.join(info['batteries'])}",
            "",
        ]
    EXPORT_FEATURES_REPORT.parent.mkdir(parents=True, exist_ok=True)
    EXPORT_FEATURES_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Отчёт по датасетам: {EXPORT_FEATURES_REPORT.name}")


# --- вспомогательное форматирование ---------------------------------------

def _fmt(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


def _fig(name: str) -> str:
    return f"figures/{name}.png"


def _plural(n: int, one: str, few: str, many: str) -> str:
    """Русская форма числительного: 1 строка / 2 строки / 5 строк."""
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _rows_batteries(n_rows: int, n_bat: int) -> str:
    return (f"{n_rows} {_plural(n_rows, 'строка', 'строки', 'строк')}, "
            f"{n_bat} {_plural(n_bat, 'батарея', 'батареи', 'батарей')}")


def _metric_good(v: str) -> str:
    return f'<span class="metric-good">{v}</span>'


def _metric_mid(v: str) -> str:
    return f'<span class="metric-mid">{v}</span>'


def _metric_bad(v: str) -> str:
    return f'<span class="metric-bad">{v}</span>'


def _fmt_metric(v) -> str:
    """MAE/RMSE: 4 знака для |v| < 1, иначе 3."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    return f"{f:.4f}" if abs(f) < 1 else f"{f:.3f}"


def _fmt_r2(v) -> str:
    """R²: 4 знака для |R²| < 1, иначе 2."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    return f"{f:.4f}" if abs(f) < 1 else f"{f:.2f}"


def _load_processed_json(fname: str) -> dict | None:
    """Чтение JSON из data/processed/; отсутствующий/битый файл → None."""
    path = PROCESSED_DIR / fname
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# --- Сравнение с baseline (5.4, 7.5) ---------------------------------------
# Начальная черта: насколько MLP лучше простых моделей (константа, линейная
# регрессия, Random Forest) на том же сплите по батареям. Значения готовые —
# data/processed/summary_baselines.json (скрипт scripts/run_baselines.py),
# в отчёте они только читаются, заново не считаются.
_BASELINE_TASK_LABELS = {
    "rul_frac": "A: RUL_frac",
    "voltage": "B: Напряжение",
    "capacity": "C: Ёмкость",
}
_BASELINE_TASK_ORDER = ("rul_frac", "voltage", "capacity")
_BASELINE_MODELS = ("mlp", "constant", "linear", "rf")
_BASELINE_MODEL_LABELS = {
    "mlp": "MLP",
    "constant": "константа (среднее по train)",
    "linear": "линейная регрессия",
    "rf": "Random Forest",
}
_BASELINE_MODEL_SHORT = {
    "mlp": "MLP",
    "constant": "константа",
    "linear": "линейная регрессия",
    "rf": "Random Forest",
}


def _load_baseline_metrics() -> dict | None:
    """Метрики MLP и baseline по трём задачам (без пересчёта)."""
    data = _load_processed_json("summary_baselines.json")
    if data and isinstance(data.get("tasks"), dict):
        data = data["tasks"]
    if not data:
        data = _load_processed_json("comparison_baselines.json")
    if not data or not all(t in data for t in _BASELINE_TASK_ORDER):
        return None
    return data


def _build_baseline_r2_table(cmp: dict) -> str:
    """Компактная таблица R²: задача × 4 модели + колонка «лучший»."""
    rows = []
    for task in _BASELINE_TASK_ORDER:
        t = cmp[task]
        best = max(_BASELINE_MODELS, key=lambda m: t[m]["r2"])
        cells = []
        for m in _BASELINE_MODELS:
            txt = _fmt_r2(t[m]["r2"])
            cells.append(f"**{txt}**" if m == best else txt)
        best_label = "MLP" if best == "mlp" else _BASELINE_MODEL_SHORT[best]
        rows.append(
            f"| {_BASELINE_TASK_LABELS[task]} | " + " | ".join(cells)
            + f" | **{best_label}** |"
        )
    return "\n".join(rows)


def _build_baseline_metrics_table(cmp: dict) -> str:
    """Полная таблица MAE / RMSE / R² по задачам и моделям."""
    rows = []
    for task in _BASELINE_TASK_ORDER:
        t = cmp[task]
        for m in _BASELINE_MODELS:
            name = "**MLP**" if m == "mlp" else _BASELINE_MODEL_SHORT[m]
            rows.append(
                f"| {_BASELINE_TASK_LABELS[task]} | {name} | "
                f"{_fmt_metric(t[m]['mae'])} | {_fmt_metric(t[m]['rmse'])} | "
                f"{_fmt_r2(t[m]['r2'])} |"
            )
    return "\n".join(rows)


def _build_baseline_block(cmp: dict) -> str:
    """Раздел 5.4 — сравнение MLP с baseline."""
    r, v, c = cmp["rul_frac"], cmp["voltage"], cmp["capacity"]
    r2_table = _build_baseline_r2_table(cmp)
    full_table = _build_baseline_metrics_table(cmp)
    return f"""\
### 5.4. Сравнение с baseline

**Что такое baseline.** Baseline (базовая модель) — простое предсказание,
с которым сравнивают модель, чтобы отделить вклад архитектуры от вклада самих
признаков. Логика такая: если модель хуже baseline, она бесполезна, и никакая
архитектура этого не оправдывает. Поэтому baseline задаёт рамку
сравнения.

**Какие baseline использованы.** Три простые модели на том же сплите по
батареям (GroupShuffleSplit, random_state = 42) и с тем же препроцессингом:

- **константа** — среднее значение цели по train-строкам, предсказанное на все
  строки теста;
- **линейная регрессия** (`sklearn.linear_model.LinearRegression`) —
  SimpleImputer(median) + StandardScaler, оба обучены только на train, затем
  линейная модель;
- **Random Forest** (`sklearn.ensemble.RandomForestRegressor`, 100 деревьев,
  random_state = 42) — median-imputer на train; scaler не нужен, древовидная
  модель инвариантна к монотонным преобразованиям.

**Результаты: R² на тесте.** Лучшая модель по каждой задаче выделена жирным.

| задача | MLP | константа | линейная регрессия | Random Forest | лучший |
|--------|-----|-----------|--------------------|---------------|--------|
{r2_table}

**Полная таблица метрик.**

| задача | метод | MAE | RMSE | R² |
|--------|-------|-----|------|-----|
{full_table}

**Что на графике.** Три панели — по одной на задачу. По оси X — четыре модели
(MLP, константа, линейная регрессия, Random Forest), по оси Y — R² на тесте.
Синим выделен MLP, серыми — baseline; пунктир — уровень R² = 0, то есть
качество константного предсказателя. Шкала по Y общая для трёх панелей.
Столбец линейной регрессии на панели A: RUL_frac уходит далеко за её нижний
предел, поэтому он показан зазубренным фрагментом у края и подписан настоящим
значением с пометкой «вне шкалы» — иначе на линейной оси остальные столбцы были
бы неразличимы.

<figure>
<img src="{_fig('baseline_comparison')}" alt="R² (test): MLP против baseline по трём задачам">
<figcaption>Рис. 5.8 — R² (test): MLP против baseline по трём задачам; MLP — синий, baseline — серые, пунктир — уровень R² = 0</figcaption>
</figure>

**Вывод по задачам.**

- **A: RUL_frac — MLP побеждает.** R²(MLP) = {_fmt_r2(r['mlp']['r2'])} против
  {_fmt_r2(r['constant']['r2'])} у константы (константа по построению даёт ровно 0)
  и {_fmt_r2(r['rf']['r2'])} у Random Forest: на 8 батареях деревья
  переобучаются и оказываются хуже константы. Линейная регрессия здесь
  **ломается об экстраполяцию**: R² = {_fmt_r2(r['linear']['r2'])}, MAE =
  {_fmt_metric(r['linear']['mae'])} доли при целях в [0, 1]. Причина: тестовая
  батарея B0006 (167 циклов) длиннее любой серии в обучающей выборке
  (максимум 71 цикл), и линейный прогноз уходит в нефизичную область. MLP —
  единственная модель, удерживающая RUL_frac в осмысленном диапазоне.
- **B: Напряжение — MLP проигрывает линейной регрессии.** R²(MLP) =
  {_fmt_r2(v['mlp']['r2'])} (MAE = {_fmt_metric(v['mlp']['mae'])} В) против
  R²(LR) = {_fmt_r2(v['linear']['r2'])} (MAE = {_fmt_metric(v['linear']['mae'])} В)
  и R²(RF) = {_fmt_r2(v['rf']['r2'])}. Тот же сплит, тот же препроцессинг — и
  простая линейная модель объясняет 87% дисперсии напряжения следующего цикла
  там, где MLP даёт около нуля. Это важная оговорка к разделу 5.2: низкий R²
  MLP здесь — не «фундаментальная нерешаемость» задачи, а свойство именно этой
  архитектуры на этом наборе.
- **C: Ёмкость — MLP уступает линейной регрессии, но обгоняет Random Forest.**
  R²(MLP) = {_fmt_r2(c['mlp']['r2'])} (MAE = {_fmt_metric(c['mlp']['mae'])} Ahr)
  против R²(LR) = {_fmt_r2(c['linear']['r2'])} (MAE =
  {_fmt_metric(c['linear']['mae'])} Ahr) и R²(RF) = {_fmt_r2(c['rf']['r2'])}.
  Линейная регрессия снова впереди: цель `capacity_next` сильно коррелирует с
  текущей ёмкостью и её лагами, и линейный предиктор выжимает из этих признаков
  больше, чем MLP.

**Итог.** MLP превосходит все три baseline **только** по RUL_frac. По напряжению
и ёмкости линейная регрессия лучше, Random Forest занимает промежуточное
положение, а константа везде остаётся около нуля (R² ≈ 0 по построению).
Метрики — в `data/processed/summary_baselines.json` (скрипт
`scripts/run_baselines.py`).
"""


def _build_baseline_analysis_block(cmp: dict) -> str:
    """Подраздел 7.5 — что следует из сравнения с baseline."""
    r, v, c = cmp["rul_frac"], cmp["voltage"], cmp["capacity"]
    return f"""\
### 7.5. Сравнение с baseline: что из этого следует

Baseline (см. определение в 5.4) — простейшее предсказание, с которым сравнивают
модель; сравнение проведено на том же сплите по батареям для константы, линейной
регрессии и Random Forest. Полные числа — в таблице и на рисунке раздела 5.4,
здесь разбирается смысл результата.

**MLP выигрывает не всегда — и это главный вывод сравнения.**

- **RUL_frac: R² = {_fmt_r2(r['mlp']['r2'])} против {_fmt_r2(r['constant']['r2'])} у
  константы.** Задача нелинейная (остаточный ресурс зависит от формы кривой
  деградации и длины серии, а не от одного признака) и требует экстраполяции за
  пределы обучающих серий — здесь MLP единственная рабочая модель.
- **Напряжение: R² = {_fmt_r2(v['mlp']['r2'])} у MLP против
  {_fmt_r2(v['linear']['r2'])} у линейной регрессии.** Напряжение следующего
  цикла почти линейно зависит от текущего напряжения и ёмкости; для такой связи
  универсальная сеть не нужна, а лишние параметры мешают.
- **Ёмкость: R² = {_fmt_r2(c['mlp']['r2'])} у MLP против
  {_fmt_r2(c['linear']['r2'])} у линейной регрессии.** Ёмкость следующего цикла
  тоже почти линейно связана с текущей ёмкостью и её лагами, поэтому линейный
  предиктор снова точнее.

**Почему так.** Сложность модели должна соответствовать сложности задачи и
объёму данных. Линейная регрессия на трёх задачах имеет 15 / 14 / 11 параметров
(число признаков плюс сдвиг), MLP — 3073 / 3009 / 2817. При 8–34 батареях в
выборке MLP переобучается, а линейная модель — нет.

**Вывод.** MLP не панацея: на двух задачах из трёх линейная регрессия даёт
лучшее качество, и это точная характеристика задач. Практический
вывод для выбора модели: линейная регрессия — рабочий вариант для напряжения и
ёмкости, MLP оправдан для RUL_frac.
"""


def _build_baseline_conclusion(cmp: dict) -> str:
    """Пункт 7 выводов — итог по baseline."""
    r, v, c = cmp["rul_frac"], cmp["voltage"], cmp["capacity"]
    return (
        f"7. **Сравнение с baseline: MLP превосходит все baseline только по "
        f"RUL_frac** (R² = {_fmt_r2(r['mlp']['r2'])} против {_fmt_r2(r['constant']['r2'])} "
        f"у константы). По напряжению и ёмкости лучше линейная регрессия: "
        f"R² = {_fmt_r2(v['linear']['r2'])} и {_fmt_r2(c['linear']['r2'])} против "
        f"{_fmt_r2(v['mlp']['r2'])} и {_fmt_r2(c['mlp']['r2'])} у MLP; Random Forest "
        f"занимает промежуточное положение. Это говорит о почти линейной природе "
        f"задач напряжения и ёмкости и о переобучении MLP на малой выборке "
        f"(см. 5.4, 7.5).\n"
    )


def _build_methods_section(cmp: dict | None = None) -> str:
    """Раздел 11 — использованные методы."""
    table = """\
## 11. Использованные методы

| Метод | Где использовано |
|---|---|
| Обучение с учителем | Все три задачи |
| MLP с прямой передачей сигнала | Dense(64) → Dropout(0.2) → Dense(32) → Dense(1) |
| Функция потерь MSE | Loss модели |
| Метрика MAE | Оценка качества на val/test |
| Обратное распространение ошибки | Обучение в Keras (`model.fit`) |
| Градиентный спуск (Adam) | `optimizer="adam"`, скорость обучения 1e-3 |
| Нормализация входов | StandardScaler, обучение только на train |
| Dropout | Слой Dropout(0.2) |
| Ранняя остановка | EarlyStopping(patience=10, restore_best_weights=True) |
| Permutation importance | Оценка важности признаков RUL_frac |
| Baseline: константа (среднее по train) | Сравнение с MLP в 5.4 |
| Baseline: линейная регрессия | Сравнение с MLP в 5.4 |
| Baseline: Random Forest | Сравнение с MLP в 5.4 |
| Сравнение с baseline | Разделы 5.4 и 7.5 |
"""
    if not cmp:
        return table
    v, c = cmp["voltage"], cmp["capacity"]
    return f"""{table}
**Итог сравнения с baseline.** Линейная регрессия оказалась лучше MLP для задач
напряжения и ёмкости: R² = {_fmt_r2(v['linear']['r2'])} и
{_fmt_r2(c['linear']['r2'])} против {_fmt_r2(v['mlp']['r2'])} и
{_fmt_r2(c['mlp']['r2'])} у MLP. Это указывает на почти линейную природу этих
задач; MLP оправдан только для RUL_frac. Подробный разбор — в 5.4 и 7.5.
"""


def build_lab1_report(results: dict, datasets: dict, n_total: int = 34,
                      n_rul: int = 8) -> str:
    m_rul = results["rul"]["test"]
    m_vol = results["voltage"]["test"]
    m_cap = results["capacity"]["test"]
    r_rul = results["rul"]
    pb_rul = r_rul.get("per_battery_mae_frac") or r_rul.get("per_battery_mae_test", {})
    pb_vol = results["voltage"].get("per_battery_mae_test", {})
    pb_cap = results["capacity"].get("per_battery_mae_test", {})

    worst_vol = max(pb_vol, key=pb_vol.get) if pb_vol else "—"
    worst_cap = max(pb_cap, key=pb_cap.get) if pb_cap else "—"

    # диапазон per-battery MAE задачи B без аномальной батареи
    _vol_others = [v for b, v in pb_vol.items() if b != worst_vol]
    vol_lo = min(_vol_others) if _vol_others else 0.0
    vol_hi = max(_vol_others) if _vol_others else 0.0

    v_mae = _metric_mid(_fmt(m_vol["mae"], 6))
    v_rmse = _metric_bad(_fmt(m_vol["rmse"], 6))
    v_r2 = _metric_bad(_fmt(m_vol["r2"], 6))
    c_mae = _metric_mid(_fmt(m_cap["mae"], 6))
    c_rmse = _metric_mid(_fmt(m_cap["rmse"], 6))
    c_r2 = _metric_good(_fmt(m_cap["r2"], 6))
    r_mae = _metric_mid(_fmt(m_rul["mae"], 6))
    r_rmse = _metric_mid(_fmt(m_rul["rmse"], 6))
    r_r2 = _metric_good(_fmt(m_rul["r2"], 6))

    # baseline (без пересчёта; при отсутствии файла блоки пропускаются)
    baseline_cmp = _load_baseline_metrics()
    if baseline_cmp:
        baseline_block = _build_baseline_block(baseline_cmp)
        baseline_analysis_block = _build_baseline_analysis_block(baseline_cmp)
        baseline_conclusion = _build_baseline_conclusion(baseline_cmp)
    else:
        baseline_block = ""
        baseline_analysis_block = ""
        baseline_conclusion = (
            "7. **Сравнение с baseline.** Метрики baseline в отчёт не попали: "
            "файл `data/processed/summary_baselines.json` не найден.\n"
        )

    feature_specs = (
        ("A: RUL_frac", "rul"),
        ("B: Напряжение", "voltage"),
        ("C: Ёмкость", "capacity"),
    )
    feature_rows = "\n".join(
        f"| {label} | {len(datasets[key]['features'])} | "
        + ", ".join(f"`{name}`" for name in datasets[key]["features"])
        + " |"
        for label, key in feature_specs
    )

    sections = []

    # ---- Титул ----------------------------------------------------------
    sections.append("""# Лабораторная работа №1 — Регрессия нейросетями

**Датасет:** NASA PCoE Battery Dataset (34 батареи)

| | |
|---|---|
| Дисциплина | Машинное обучение: регрессия |
| Автор | студент |
| Дата | 23 сентября 2026 г. |
| Инструменты | Python 3.13, Keras/TensorFlow, scikit-learn, pandas, matplotlib, seaborn |

**Задача.** Одной MLP-архитектурой решить три задачи регрессии по циклам заряда/разряда
литий-ионных батарей: остаточный ресурс (RUL), напряжение следующего цикла, ёмкость
следующего цикла. Сплит строго по батареям, оценка — MAE / RMSE / R² на тесте.
""")

    # ---- 2. Постановка задачи -------------------------------------------
    sections.append("""
## 2. Постановка задачи

**Регрессия** предсказывает непрерывную величину по набору признаков (в отличие от
классификации, где предсказывается класс). Здесь один пайплайн строит три модели:

| № | задача | цель | единица | батарей |
|---|--------|------|---------|---------|
| A | RUL | нормированная доля остаточного ресурса `RUL_frac` | доли (0–1) | 8 |
| B | напряжение | напряжение следующего цикла (`voltage_mean_next`) | В | 34 |
| C | ёмкость | ёмкость следующего цикла (`capacity_next`) | Ahr | 33* |

**Примечание:** в датасете 34 батареи, но датасет C после `dropna` по цели и признакам содержит 33:
у B0052 всего 4 discharge-цикла, для неё не набирается строка ни с одним полным лагом.

Задач три, потому что: (1) это покрывает формулировку «прогнозирование числовых
параметров», (2) полную кривую деградации (значит, осмысленный RUL) имеют только
8 из 34 батарей, все 34 полезны для напряжения и ёмкости.
""")

    # ---- 3. Данные --------------------------------------------------------
    sections.append("""
## 3. Данные

**Источник:** NASA PCoE Battery (файлы `data/raw/*.mat`, B0005–B0056). Каждый файл —
журнал циклов charge / discharge / impedance: напряжение, ток, температура, ёмкость.

Для классификации кривой деградации вводится виртуальный порог останова
EOL = 0.7 · cap0 (cap0 — начальная ёмкость батареи):

| категория | кол-во | примеры | роль |
|-----------|--------|---------|------|
| полная кривая деградации | 8 | B0005, B0006, B0018, B0045–B0048, B0053 | RUL + B + C |
| censored (без EOL) | 12 | B0007, B0025–B0028, B0029–B0032, B0038 | B, C |
| аномальные (резкие/мусорные падения) | 11 | B0033, B0034, B0036, B0039, B0041, B0050–B0052, B0054–B0056 | B, C |
| короткие (быстрый EOL) | 3 | B0042–B0044 | B, C |

Для RUL остаются только 8 батарей с полной длинной кривой: censored не имеют EOL,
аномальные падают почти сразу, у коротких слишком мало полезных циклов.
""")

    # ---- 4. Методология ----------------------------------------------------
    sections.append(f"""
## 4. Методология

### 4.1. Теоретическая основа

**Многослойный персептрон (MLP).**
Модель — сеть с прямой передачей сигнала: входной слой, скрытые слои,
выходной слой. Каждый нейрон вычисляет взвешенную сумму входов и применяет
функцию активации. В работе используется ReLU в скрытых слоях и линейный
выход для регрессии.

**Метод обратного распространения ошибки.**
Обучение сети состоит из двух проходов:
(1) прямой проход — вычисление выхода сети;
(2) обратный проход — вычисление градиента ошибки по весам
через цепное правило. Градиент распространяется от выходного слоя
к входному.

**Функции ошибок.**
Для регрессии используются:<br>
MSE = (1/n) · Σ(yᵢ − ŷᵢ)² — средняя квадратичная ошибка (функция потерь);<br>
MAE = (1/n) · Σ|yᵢ − ŷᵢ| — средняя абсолютная ошибка (метрика качества).<br>
MSE сильнее штрафует большие ошибки, MAE — устойчивее к выбросам.
В работе MSE используется как функция потерь, MAE — как метрика качества.

**Градиентный спуск.**
Веса обновляются по правилу:<br>
w(t+1) = w(t) − α · ∂E/∂w,<br>
где α — скорость обучения, ∂E/∂w — градиент ошибки по весу.
В работе используется оптимизатор **Adam** — современная реализация
градиентного спуска с моментом и адаптивным шагом.

**Нормализация входов.**
Признаки приводятся к единому масштабу:<br>
xᵢ' = (xᵢ − x̄) / σᵢ,<br>
где x̄ — среднее, σᵢ — стандартное отклонение. Это ускоряет обучение
и стабилизирует градиентный спуск. В работе используется StandardScaler,
обученный только на train.

**Регуляризация.**
Для борьбы с переобучением используются Dropout (случайное отключение
нейронов при обучении) и EarlyStopping (остановка при отсутствии улучшения
на валидации).

### 4.2. Признаки задач

На вход сети подаются только физические признаки цикла: статистики измерений
одного цикла, их производные и лаги. Метаданные батареи (идентификатор, дата,
номер строки) и длина серии нужны для группировки, сортировки и построения цели,
но в признаки не входят.

| задача | число признаков | `feature_cols` |
|--------|-----------------|----------------|
{feature_rows}

Лаги построены сдвигом назад (`shift(+1)`, `shift(+2)`, `shift(+3)`), то есть
собираются только по **прошлым** циклам. Значение следующего цикла
(`voltage_mean_next`, `capacity_next`) используется исключительно как цель
обучения — признака из будущего в сеть не попадает.

### 4.3. Пайплайн

1. **Парсинг .mat** — журнал циклов превращается в таблицу discharge-циклов
   (одна строка = один цикл, агрегированные статистики измерений цикла).
2. **Чистка** — удаляются только физически невозможные значения (ёмкость вне
   [0, 2.6], отрицательные напряжения, импедансы вне [0, 1]); субпороговые
   (ниже 0.5 Ahr) ёмкости сохраняются, т.к. это реальные данные деградации.
3. **Признаки цикла** — измерения цикла + лаги (`voltage_mean_lag1/lag2`,
   `capacity_lag1/lag2/lag3`) + производные (`voltage_diff`, `capacity_diff`,
   `capacity_slope`, `discharge_rate`) + нормированная ёмкость
   `capacity_ratio = capacity / cap0`, где `cap0` — медиана ёмкостей первых
   стабильных циклов (3–8) батареи. Дополнительно считается длина серии —
   она нужна только для нормировки цели RUL.
4. **Цели**:
   - A: `RUL_cycles` — остаток в циклах (длина серии минус номер цикла), цель
     обучения — нормированная доля `RUL_frac = RUL_cycles / total_cycles` (0–1);
   - B: `voltage_mean_next = voltage_mean.shift(-1)`;
   - C: `capacity_next = capacity.shift(-1)`.
5. **Архитектура (общий MLP-шаблон для всех задач):** входы различаются
   (`Input(14)` / `Input(13)` / `Input(10)`), скрытая часть общая:
   `Dense(64, relu) → Dropout(0.2) → Dense(32, relu) → Dense(1)`.
   Loss = MSE, метрика = MAE, EarlyStopping(patience=10,
   restore_best_weights=True), ≤ 200 эпох, Adam(1e-3), batch = 32, seed = 42.
   Для модели RUL: **3073** параметра; для напряжения — 3009, для ёмкости — 2817.
6. **Препроцессинг:** SimpleImputer(median) + StandardScaler, обучение только
   на train.
7. **Сплит строго по батареям:** GroupShuffleSplit(test_size=0.25, random_state=42)
   применяется дважды → train / val / test; пересечение групп исключено.
""")

    # ---- 5. Результаты -----------------------------------------------------
    rul_pb_text = ", ".join(f"{b} = {_fmt(v, 3)}" for b, v in sorted(pb_rul.items()))
    sections.append(f"""
## 5. Результаты

### 5.1. RUL_frac (8 батарей)

Тест: {_rows_batteries(r_rul['n_rows']['test'], r_rul['n_batteries']['test'])}
({', '.join(r_rul['split']['test'])}).
Per-battery MAE_frac: {rul_pb_text}.

| метрика | значение | оценка |
|---|---|---|
| MAE_frac | {r_mae} | в пределах ориентира 0.05–0.15 |
| RMSE_frac | {r_rmse} | близко к MAE |
| R²_frac | {r_r2} | сильная объяснённая дисперсия |
| MAE_cycles ≈ MAE_frac × средняя длина серии теста | {_fmt(r_rul['mae_cycles'], 1)} циклов | для интерпретации |

Средняя длина серии тестовых батарей = {_fmt(r_rul['mean_total_cycles_test'], 1)}
(B0006 = 167, B0047 = 71). Почему цель нормирована на длину серии — в 7.1.

**Что на графике.** По оси X — истинное значение RUL_frac (0–1),
по оси Y — предсказанное. Каждая точка — один discharge-цикл тестовой батареи.
Пунктирная линия — идеальное совпадение (y = x). Вывод: точки лежат
вокруг диагонали, модель объясняет форму кривой деградации.

<figure>
<img src="{_fig('rul_frac_predictions')}" alt="RUL_frac: предсказания">
<figcaption>Рис. 5.1 — RUL_frac: предсказанные vs истинные доли (тест)</figcaption>
</figure>

**Что на графике.** По оси X — истинное значение RUL_frac,
по оси Y — остаток (предсказание − истина). Пунктирная линия y = 0 —
идеальный случай. Вывод: остатки распределены вокруг нуля без выраженной
структуры, модель адекватна.

<figure>
<img src="{_fig('rul_frac_residuals')}" alt="RUL_frac: остатки">
<figcaption>Рис. 5.2 — Остатки модели RUL_frac (тест)</figcaption>
</figure>

**Что на графике.** Одна и та же модель в двух единицах измерения остаточного
ресурса: слева — нормированная доля (0–1), справа — та же величина,
пересчитанная в циклы (RUL_frac · длина серии) против истинного `RUL_cycles`.
Пунктир — идеал. Вывод: в циклах ошибка составляет около
{_fmt(r_rul['mae_cycles'], 1)} цикла на цикл, то есть оценка в долях читается
тем же качеством, но в других единицах.

<figure>
<img src="{_fig('09_rul_vs_rul_frac')}" alt="RUL_frac: доли и пересчёт в циклы">
<figcaption>Рис. 5.3 — RUL_frac в долях (слева) и в пересчёте на циклы (справа)
на одном тестовом сплите</figcaption>
</figure>

### 5.2. Напряжение (34 батареи)

| метрика | значение | оценка |
|---|---|---|
| MAE | {v_mae} | ошибка удерживается в пределах 0.06–0.25 В на обычных батареях |
| RMSE | {v_rmse} | усиливается вкладом выбросов |
| R² | {v_r2} | низкий; на результат сильно влияет {worst_vol} |

Тест: {_rows_batteries(results['voltage']['n_rows']['test'], results['voltage']['n_batteries']['test'])}.
Худшая батарея теста — {worst_vol} (MAE {_fmt(pb_vol.get(worst_vol), 3)} В против
{_fmt(vol_lo, 2)}–{_fmt(vol_hi, 2)} В у остальных); без неё ошибка заметно ниже,
поэтому агрегированные MAE и низкий R² не отражают качество на основной части
батарей. Подробное сравнение с простыми моделями — в 5.4.

**Что на графике.** По оси X — истинное напряжение следующего цикла (В),
по оси Y — предсказанное. Цвет — батареи теста, пунктир — идеал.
Вывод: точки плотно вдоль диагонали у всех батарей, кроме {worst_vol},
которая даёт основной вклад в ошибку.

<figure>
<img src="{_fig('voltage_predictions')}" alt="Напряжение: предсказания">
<figcaption>Рис. 5.4 — Напряжение: предсказанные vs истинные значения (тест)</figcaption>
</figure>

**Что на графике.** По оси X — истинное напряжение, по оси Y —
остаток. Пунктир y = 0. Вывод: остатки вокруг нуля, отдельные выбросы —
строки аномальной батареи.

<figure>
<img src="{_fig('voltage_residuals')}" alt="Напряжение: остатки">
<figcaption>Рис. 5.5 — Остатки модели напряжения (тест)</figcaption>
</figure>

### 5.3. Ёмкость (33 батареи)

| метрика | значение | оценка |
|---|---|---|
| MAE | {c_mae} | устойчивое качество по всей совокупности |
| RMSE | {c_rmse} | заметно выше MAE из-за выбросов |
| R² | {c_r2} | высокая объяснённая дисперсия |

Тест: {_rows_batteries(results['capacity']['n_rows']['test'], results['capacity']['n_batteries']['test'])}.
B0052 выпала из датасета после `dropna` (всего 4 discharge-цикла, не
набирается строка ни с одним полным лагом), поэтому здесь 33 батареи, а не 34.
Худшая батарея теста — {worst_cap} (MAE {_fmt(pb_cap.get(worst_cap), 3)} Ahr).

**Что на графике.** По оси X — истинная ёмкость следующего
цикла (Ahr), по оси Y — предсказанная. Цвет — батареи теста. Пунктир — идеал.
Вывод: точки плотно вдоль диагонали; ёмкость даёт высокое качество,
но по R² уступает RUL_frac.

<figure>
<img src="{_fig('capacity_predictions')}" alt="Ёмкость: предсказания">
<figcaption>Рис. 5.6 — Ёмкость: предсказания (тест)</figcaption>
</figure>

**Что на графике.** По оси X — истинная ёмкость, по оси Y —
остаток. Пунктир y = 0. Вывод: остатки вокруг нуля, кластер около 0 —
аномальные батареи.

<figure>
<img src="{_fig('capacity_residuals')}" alt="Ёмкость: остатки">
<figcaption>Рис. 5.7 — Остатки модели ёмкости (тест)</figcaption>
</figure>
""")

    if baseline_block:
        sections.append(baseline_block)

    # ---- 6. Сравнение ------------------------------------------------------
    comparison_rows = []
    for label, key, unit in (("A: RUL_frac", "rul", "доли"),
                             ("B: Напряжение", "voltage", "В"),
                             ("C: Ёмкость", "capacity", "Ahr")):
        res = results[key]
        m = res["test"]
        if key == "rul":
            mae_s, rmse_s, r2_s = r_mae, r_rmse, r_r2
        elif key == "voltage":
            mae_s, rmse_s, r2_s = v_mae, v_rmse, v_r2
        else:
            mae_s, rmse_s, r2_s = c_mae, c_rmse, c_r2
        comparison_rows.append(
            f"| {label} | {unit} | {mae_s} | {rmse_s} | {r2_s} | "
            f"{res['n_rows']['test']} | {res['n_batteries']['test']} |"
        )
    comparison_table = "\n".join(comparison_rows)

    sections.append(f"""
## 6. Сравнение

| задача | единица | MAE (test) | RMSE (test) | R² (test) | строк теста | батарей теста |
|--------|---------|------------|-------------|-----------|-------------|----------------|
{comparison_table}

Цвет: {_metric_good('■')} хорошо, {_metric_mid('■')} средне,
{_metric_bad('■')} плохо. Легенда метрик: MAE/RMSE — в единицах цели
(доли / В / Ahr), R² — безразмерен.

**Что на графике.** Три панели — MAE, RMSE и R²; в каждой три столбца, по одному
на задачу. Под столбцами подписаны значение и единица измерения. Цвет: красный —
RUL_frac, синий — напряжение, зелёный — ёмкость. Панель R² ограничена диапазоном
0–1, поэтому у напряжения (R² = {_fmt(m_vol['r2'], 3)}) столбец почти не виден —
это длина шкалы, а не обрезка. Вывод: MAE и RMSE у RUL_frac и ёмкости
сопоставимы, а напряжение отстаёт по объяснённой дисперсии.

<figure>
<img src="{_fig('01_comparison_metrics')}" alt="Сравнение метрик">
<figcaption>Рис. 6.1 — MAE / RMSE / R² трёх задач (единицы на столбцах)</figcaption>
</figure>

**Что на графике.** По оси X — эпохи, по оси Y — val MAE, нормированный к 0–1
(нормировка нужна, чтобы задачи с разными единицами цели читались на одной оси).
Три кривые: красная — RUL_frac, синяя — напряжение, зелёная — ёмкость; в легенде
указано число эпох, на котором EarlyStopping остановил обучение. Вывод: кривые
val MAE использованы для контроля переобучения, его же числа (train / val / test)
приведены в 7.1.

<figure>
<img src="{_fig('03_training_curves_all')}" alt="Кривые обучения">
<figcaption>Рис. 6.2 — Кривые обучения: val MAE (нормирован к 0–1) по эпохам</figcaption>
</figure>
""")

    # ---- 7. Анализ ---------------------------------------------------------
    sections.append(f"""
## 7. Анализ

### 7.1. RUL_frac: выбор цели и контроль переобучения

**Почему цель нормирована.** Остаточный ресурс в абсолютных циклах зависит от
длины серии: у длинных батарей абсолютный RUL больше, и модель вынуждена
экстраполировать к сериям длиннее обучающих. Нормировка
`RUL_frac = RUL_cycles / total_cycles` приводит цели всех батарей к общему
интервалу [0, 1] и убирает эту зависимость. Полученное качество:
R² = {_fmt(m_rul['r2'], 6)} (MAE = {_fmt(m_rul['mae'], 6)} доли, то есть около
{_fmt(r_rul['mae_cycles'], 1)} цикла) — и это нормированная величина, одинаково
сравнимая для батарей с разной длиной серии.

**Контроль переобучения.** Train MAE = {_fmt(r_rul['train']['mae'], 6)},
val MAE = {_fmt(r_rul['val']['mae'], 6)}, test MAE = {_fmt(m_rul['mae'], 6)}.
Разрыв train/val ≈ {_fmt(r_rul['val']['mae'] - r_rul['train']['mae'], 6)}
указывает на умеренный обобщающий разрыв, а не на драматичную деградацию;
ранняя остановка и Dropout ограничивают переобучение.

### 7.2. Feature importance (permutation)

**Feature importance (без утечки).** Permutation importance для
RUL_frac пересчитана по out-of-sample схеме: `SimpleImputer`/`StandardScaler` и
сама MLP обучаются **только на train-батареях**
({', '.join(r_rul['split']['train'])}), а значимость
измеряется перетасовкой признака на {r_rul['n_batteries']['test']} **тестовых**
батареях ({', '.join(r_rul['split']['test'])}), которых модель
никогда не видела (`scoring="r2"`, `n_repeats=5`, базовый R² модели на тесте =
{_fmt(m_rul['r2'], 2)}). Топ-3 — `temp_max` (9.17 ± 0.34), `temp_mean` (5.91),
`temp_min` (1.21); далее `current_mean` (0.48), `capacity_ratio` (0.46),
`time_total` (0.29), `voltage_mean` (0.11), `capacity` (0.11),
`discharge_rate` (0.08), `temp_range` (0.06), `voltage_min` (0.02),
`voltage_range` (0.007), `voltage_std` (0.002), `voltage_max` (−0.01).

**Как это читать.** Permutation importance показывает вклад признака в точность
модели на тех батареях, на которых она проверяется. Три температурных признака
дают основной вклад, вклады остальных существенно меньше, `voltage_max` — около
нуля (перетасовка почти не меняет R²). Высокий вклад температурных признаков
означает, что на этом наборе модель опирается прежде всего на условия съёмки,
а не на физику деградации ёмкости, поэтому переносить такой прогноз на батареи с
другими условиями съёмки рискованно.

**Что на графике.** Горизонтальный bar chart: по оси X — снижение R² при
перетасовке признака (mean ± std по 5 повторам), по оси Y — 14 признаков RUL.
Подпись на графике фиксирует схему: fit imputer/scaler/MLP — только на train
({_rows_batteries(r_rul['n_rows']['train'], r_rul['n_batteries']['train'])}),
importance — test ({_rows_batteries(r_rul['n_rows']['test'], r_rul['n_batteries']['test'])},
базовый R² = {_fmt(m_rul['r2'], 2)}).

<figure>
<img src="{_fig('08_feature_importance')}" alt="Feature importance: fit на train, перетасовка на тесте">
<figcaption>Рис. 7.1 — Permutation importance RUL_frac (fit только на train, подсчёт на тесте)</figcaption>
</figure>

### 7.3. Корреляции признаков с целью

**Корреляции (линейные).** По модулю линейной корреляции с `RUL_frac` главные
предикторы — `capacity_ratio` (r = 0.63) и `capacity` (r = 0.45). Корреляция
измеряет только линейную связь и ничего не говорит о том, использует ли признак
модель, — поэтому картина важности на рис. 7.1 (permutation) отличается от
картины корреляций здесь.

**Что на графике.** Тепловая карта корреляций топ-10 признаков
с целью RUL_frac. Цвет: красный — положительная корреляция, синий —
отрицательная. Числа в клетках — значения r.

<figure>
<img src="{_fig('06_correlation_heatmap')}" alt="Тепловая карта корреляций">
<figcaption>Рис. 7.2 — Корреляции признаков RUL_frac (топ-10 признаков по модулю корреляции с целью)</figcaption>
</figure>

### 7.4. Аномалии данных

**Аномалии — реальные свойства датасета.**

- **{worst_vol}** — мусорные/одиночные чтения напряжения в исходных файлах;
  строки нельзя «вылечить» признаками. В тесте напряжения она даёт MAE около
  {_fmt(pb_vol.get(worst_vol), 3)} В и завышает агрегированные метрики задачи B.
- **B0042–B0044** — короткие серии с немедленным падением ёмкости (EOL на
  ~30-м цикле); участвуют в B/C, но не дают осмысленного RUL.
- **B0052** — всего 4 discharge-цикла: не набирает строк ни с одним полным лагом и
  выпадает из датасета C после `dropna` (33 батареи).
- **Ёмкость < 0.5 Ahr** в исходных кривых — сохранена как реальные данные
  деградации (красные точки на рис. 7.3).

**Что на графике.** Кривые деградации аномальных батарей. Красные
точки — циклы с capacity_ratio < 0.5. Вывод: B0033, B0034, B0036, B0039,
B0041 имеют резкие падения ёмкости — реальные аномалии.

<figure>
<img src="{_fig('07_anomalous_batteries')}" alt="Аномальные батареи">
<figcaption>Рис. 7.3 — Аномальные батареи: резкие падения ёмкости (красным цикла с capacity_ratio &lt; 0.5)</figcaption>
</figure>

**Что на графике.** Три панели: RUL_frac, напряжение, ёмкость.
По оси Y — батареи теста, по оси X — MAE. Вывод: для напряжения выброс —
{worst_vol} ({_fmt(pb_vol.get(worst_vol), 3)} В), для ёмкости — {worst_cap}
({_fmt(pb_cap.get(worst_cap), 3)} Ahr), для RUL_frac — B0006 и B0047.

<figure>
<img src="{_fig('02_per_battery_mae')}" alt="MAE по батареям теста">
<figcaption>Рис. 7.4 — MAE по батареям теста для трёх задач</figcaption>
</figure>

**Что на графике.** Кривые деградации всех {n_total} батарей: по оси X —
номер цикла, по оси Y — ёмкость (Ahr). Вывод: видны три типа
кривых — плавное убывание, резкие падения, короткие серии.

<figure>
<img src="{_fig('capacity_degradation')}" alt="Кривые деградации">
<figcaption>Рис. 7.5 — Кривые деградации всех {n_total} батарей (ёмкость по циклам)</figcaption>
</figure>
""")

    if baseline_analysis_block:
        sections.append(baseline_analysis_block)

    # ---- 8. Ограничения ----------------------------------------------------
    sections.append(f"""
## 8. Ограничения

- Для RUL только {n_rul} батарей: маленькая выборка, тест — 2 батареи (25%);
  оценка метрик сильно зависит от того, какие батареи попали в тест.
- Длина серии известна в датасете заранее, в реальной эксплуатации она
  неизвестна, поэтому MAE ≈ {_fmt(r_rul['mae_cycles'], 1)} цикла — приближённая
  интерпретация нормированной метрики, а не независимая метрика.
- Censored-батареи не имеют EOL по порогу 0.7 · cap0 — их RUL не определён
  (свойство датасета, не пайплайна).
- Задача C обучается на 33 батареях: B0052 выпадает после `dropna`.
- Модель табличная, без физики (импеданс, температурные зависимости): признак —
  статистики цикла, а не полные кривые разряда.
- Аномальные батареи ({worst_vol} и др.) остаются в датасетах B/C и ухудшают
  метрики.
- MLP переобучается на малой выборке: 8–34 батареи на 2817–3073 параметров, и на
  двух задачах из трёх линейная регрессия с 11–14 параметрами даёт лучшее
  качество (5.4, 7.5).
- Перенос на батареи с другими условиями съёмки проверен: R² падает до −150.336
  (24↔4 °C, `temp_check.json`), то есть модель не переносится между температурами.
  R² 0.802 — оценка внутри распределения (7.2).
""")

    # ---- 9. Выводы ---------------------------------------------------------
    sections.append(f"""
## 9. Выводы

1. Один MLP-шаблон решает все три задачи регрессии со сплитом строго по
   батареям: RUL — `Input(14)` и 3073 параметра, напряжение — `Input(13)`
   и 3009, ёмкость — `Input(10)` и 2817.
2. **RUL_frac:** MAE = {_fmt(m_rul['mae'], 3)}, RMSE = {_fmt(m_rul['rmse'], 3)},
   R² = {_fmt(m_rul['r2'], 3)} — нормировка цели на длину серии сняла
   зависимость от длины кривой; в интерпретации это около
   {_fmt(r_rul['mae_cycles'], 1)} цикла.
3. **Напряжение:** MAE = {_fmt(m_vol['mae'], 3)} В, RMSE =
   {_fmt(m_vol['rmse'], 3)}, R² = {_fmt(m_vol['r2'], 3)} — низкое объяснение
   дисперсии; аномальная {worst_vol} (MAE {_fmt(pb_vol.get(worst_vol), 3)} В против
   {_fmt(vol_lo, 2)}–{_fmt(vol_hi, 2)} В у остальных батарей теста) остаётся
   главным источником агрегированной ошибки.
4. **Ёмкость:** MAE = {_fmt(m_cap['mae'], 3)} Ahr, RMSE =
   {_fmt(m_cap['rmse'], 3)}, R² = {_fmt(m_cap['r2'], 3)} — высокое качество
   благодаря сильной связи цели с текущей ёмкостью и её лагами.
5. Все 34 батареи задействованы (RUL — {n_rul} с полной кривой, напряжение — 34,
   ёмкость — 33 после dropna); ограничения датасета задокументированы,
   а не скрыты.
6. **Важность признаков:** permutation importance посчитана вне обучающей
   выборки (fit на train, перетасовка на тесте, `scoring="r2"`, `n_repeats=5`):
   топ-3 — `temp_max` (9.17), `temp_mean` (5.91), `temp_min` (1.21), то есть
   прогноз опирается прежде всего на условия съёмки, а не на физику деградации.
{baseline_conclusion}""")

    # ---- 10. Приложение ----------------------------------------------------
    sections.append(f"""
## 10. Приложение

**Схема пайплайна и архитектуры.**

**Что на схеме.** Пайплайн обработки: .mat → parser → clean →
features → 3 датасета → 3 модели → метрики → отчёт.

<figure>
<img src="{_fig('04_pipeline_schema')}" alt="Схема пайплайна">
<figcaption>Рис. 10.1 — Пайплайн: .mat → parser → clean → features → 3 датасета → 3 модели → метрики → отчёт</figcaption>
</figure>

**Что на схеме.** Архитектура MLP для RUL: Input(14) → Dense(64, ReLU) →
Dropout(0.2) → Dense(32, ReLU) → Dense(1). Всего 3073 параметра.

<figure>
<img src="{_fig('05_model_architecture')}" alt="Архитектура сети">
<figcaption>Рис. 10.2 — Архитектура MLP для RUL: Input(14) → Dense(64) → Dropout(0.2) → Dense(32) → Dense(1), 3073 параметра</figcaption>
</figure>

**Что на графике.** Итоговая сводка: метрики трёх задач, предсказания
RUL_frac, деградация ёмкости, кривые обучения.

<figure>
<img src="{_fig('10_summary_dashboard')}" alt="Итоговая сводка">
<figcaption>Рис. 10.3 — Итоговая сводка (метрики, предсказания RUL_frac, деградация, кривые обучения)</figcaption>
</figure>

**Выходные файлы пайплайна.**

| файл | содержание |
|---|---|
| `metrics_rul.json` | метрики RUL_frac (train/val/test, per-battery, split) |
| `metrics_voltage.json` / `metrics_capacity.json` | метрики задач B/C |
| `summary_metrics.json` | сводка метрик трёх задач |
| `summary_baselines.json` | метрики MLP, константы, линейной регрессии и Random Forest по трём задачам |
| `comparison_baselines.json` | те же метрики в плоском виде (задача × модель) |
| `battery_rul.parquet` / `battery_voltage.parquet` / `battery_capacity.parquet` | датасеты задач |
| `model_rul.keras` / `model_voltage.keras` / `model_capacity.keras` | обученные модели |
| `battery_features.parquet/csv/xlsx/json` | таблица признаков 34 батарей |
| `../reports/figures/baseline_comparison.png` | R² (test): MLP против baseline по трём задачам |

**Воспроизводимость.** `python scripts/run_all.py` пересобирает весь пайплайн
(парсинг → признаки → обучение → таблицы метрик → графики → HTML-отчёт) с
фиксированными семенами; `python -m pytest tests -q` — 24 теста;
`python scripts/check_leakage.py` — проверка утечек (состав признаков против
чёрного списка колонок, знаки лагов, пересечения сплита, обучение нормализатора
только на train); `python scripts/run_baselines.py` — метрики baseline;
`python scripts/run_baseline_chart.py` — пересборка графика
`baseline_comparison.png` по сохранённым метрикам без повторного обучения.
""")

    # ---- 11. Использованные методы -----------------------------------------
    sections.append(_build_methods_section(baseline_cmp))

    # ---- сборка -------------------------------------------------------------
    md = "\n".join(sections)
    LAB1_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LAB1_REPORT_PATH.write_text(md, encoding="utf-8")
    print(f"Отчёт: {LAB1_REPORT_PATH} ({len(md)} символов)")
    return md
