"""Preprocessing & split data bebas data leakage untuk Skenario 1-4."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from .config import DATA_PATH, HASIL_BERSAMA_DIR, RANDOM_STATE, TARGET_COL, TEST_SIZE, VAL_SIZE


def load_and_check_data(data_path: Path = DATA_PATH, sample_frac: float | None = None):
    df = pd.read_csv(data_path)
    if sample_frac is not None and 0 < sample_frac < 1.0:
        df = (
            df.groupby(TARGET_COL, group_keys=False)
            .apply(lambda g: g.sample(frac=sample_frac, random_state=RANDOM_STATE))
            .reset_index(drop=True)
        )
    missing_df = pd.DataFrame({
        "kolom": df.columns,
        "jumlah_missing": df.isnull().sum().values,
        "persen_missing": (df.isnull().sum().values / len(df) * 100.0),
    })
    return df, missing_df


def prepare_split_and_scale(
    df: pd.DataFrame,
    shared_dir: Path = HASIL_BERSAMA_DIR,
    save_artifacts: bool = True,
):
    X = df.drop(columns=[TARGET_COL]).copy()
    y_raw = df[TARGET_COL].copy()
    kelas_asli = np.sort(y_raw.unique())
    label_mapping = {int(k): int(i) for i, k in enumerate(kelas_asli)}
    y = y_raw.map(label_mapping).astype("int32")

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train_fit, X_val, y_train_fit, y_val = train_test_split(
        X_train_full, y_train_full, test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=y_train_full
    )

    idx_tr = np.asarray(X_train_fit.index)
    idx_va = np.asarray(X_val.index)
    idx_te = np.asarray(X_test.index)
    assert set(idx_tr).isdisjoint(idx_va) and set(idx_tr).isdisjoint(idx_te) and set(idx_va).isdisjoint(idx_te)

    # Fit MinMaxScaler HANYA pada TrainFit (mencegah data leakage)
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_tr = scaler.fit_transform(X_train_fit.astype("float64")).astype("float32")
    X_va = scaler.transform(X_val.astype("float64")).astype("float32")
    X_te = scaler.transform(X_test.astype("float64")).astype("float32")

    if save_artifacts:
        shared_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(shared_dir / "split_indices.npz", train_fit=idx_tr, val=idx_va, test=idx_te)
        joblib.dump(scaler, shared_dir / "minmax_scaler.joblib")
        (shared_dir / "label_mapping.json").write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")
        (shared_dir / "feature_schema.json").write_text(
            json.dumps({"feature_columns": list(X.columns), "num_features": int(X.shape[1])}, indent=2),
            encoding="utf-8",
        )

    return (
        X_tr,
        X_va,
        X_te,
        np.asarray(y_train_fit, dtype="int32"),
        np.asarray(y_val, dtype="int32"),
        np.asarray(y_test, dtype="int32"),
        kelas_asli,
        list(X.columns),
        scaler,
    )
