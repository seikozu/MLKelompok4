"""Konfigurasi eksperimen bersama untuk Skenario 1-4 (dan referensi Orang C)."""

import json
import os
import random
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "covtype.csv"
HASIL_BERSAMA_DIR = PROJECT_DIR / "hasil_bersama"
HASIL_A_DIR = PROJECT_DIR / "hasil_baseline_chisquare"
HASIL_B_DIR = PROJECT_DIR / "hasil_imbalanced"

TARGET_COL = "Cover_Type"
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.10
CHI2_K = 25
SAMPLING_STRATEGY = "auto"

EPOCHS = 30
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3


def set_all_seeds(seed: int = RANDOM_STATE) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def save_shared_config(output_dir: Path = HASIL_BERSAMA_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "dataset": "covtype.csv",
        "target_col": TARGET_COL,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "val_size_from_train": VAL_SIZE,
        "chi2_k": CHI2_K,
        "ros_sampling_strategy": SAMPLING_STRATEGY,
        "rus_sampling_strategy": SAMPLING_STRATEGY,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss": "sparse_categorical_crossentropy",
        "dtype": "float32",
    }
    out_path = output_dir / "konfigurasi_eksperimen.json"
    out_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return out_path
