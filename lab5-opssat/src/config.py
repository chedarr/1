"""Единая конфигурация лабораторной работы №5."""
from __future__ import annotations

import os
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data"
TRAIN_DIR = DATA / "train"
TEST_DIR = DATA / "test"
LABELS = PROJECT_ROOT / "labeled_anomalies.csv"
LEGACY_DIR = DATA / "2018-05-19_15.00.10"

JSON_DIR = PROJECT_ROOT / "json"
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
ERRORS = REPORTS / "errors"
DOCS = PROJECT_ROOT / "docs"

SEED = 42

# Данные и окна
WINDOW_SIZE = 64
LATENT_DIM = 16
VAL_FRACTION = 0.15
TRAIN_STRIDE = 4
EVAL_STRIDE = 8
EXPECTED_CHANNELS = 81
EXPECTED_SMAP = 54
EXPECTED_MSL = 27

TINY_TRAIN = (
    "D-12", "A-6", "A-5", "A-8", "A-9",
    "S-2", "C-2", "T-9", "T-8",
)

ABLATION_CHANNELS = (
    "D-2", "A-1", "A-7", "F-3", "P-1",
    "M-6", "F-5", "M-1", "D-15", "M-3",
)

PLOT_CHANNELS = ("A-1", "D-2", "M-6", "F-5", "M-1", "P-1")

# Обучение
BATCH_SIZE = 32
EPOCHS = 30
ABLATION_EPOCHS = 20
PATIENCE = 6
LEARNING_RATE = 1e-3
DROPOUT = 0.2

# Вариант ошибки реконструкции, зафиксированный до test:
# "mean" — среднее |Δ| по признакам и точкам окна (основной),
# "target" — только целевой признак (столбец 0).
# "zscore" — аффинное преобразование mean, метрики не меняет; см. отчёт.
ERROR_VARIANT = "mean"

# Порог и метрики
THRESHOLD_QUANTILE = 0.99
DYNAMIC_WINDOW = 288
DYNAMIC_K = 4.0
BETA = 0.5
EVENT_GAP = 12

# Железо: GPU 8 ГБ, обучение фактически на CPU
MAX_VRAM_GB = 3.5
MIXED_PRECISION = False


def load_labels():
    """Метки без дубля P-2: первая строка канала считается канонической."""
    import pandas as pd

    frame = pd.read_csv(LABELS)
    return frame.drop_duplicates("chan_id", keep="first").reset_index(drop=True)


_RUNTIME_CONFIGURED = False


def configure_runtime(seed: int = SEED) -> None:
    """Seed, потоки CPU и лимит VRAM; на CPU mixed precision отключён.

    Повторный вызов безопасен: потоки и GPU настраиваются один раз,
    seed'ы переустанавливаются при каждом вызове (нужно для серии seed'ов).
    """
    global _RUNTIME_CONFIGURED
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    random.seed(seed)

    import numpy as np

    np.random.seed(seed)

    import tensorflow as tf

    if not _RUNTIME_CONFIGURED:
        tf.config.threading.set_intra_op_parallelism_threads(6)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            try:
                tf.config.set_logical_device_configuration(
                    gpu,
                    [tf.config.LogicalDeviceConfiguration(memory_limit=int(MAX_VRAM_GB * 1024))],
                )
            except RuntimeError:
                pass
        if MIXED_PRECISION and gpus:
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
        _RUNTIME_CONFIGURED = True

    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)
