# -*- coding: utf-8 -*-
"""
UAS PRAKTIKUM MACHINE LEARNING - ORANG B
1D CNN Imbalanced Classification pada Dataset Forest Cover Type (covtype.csv)
Skenario 3: Random Oversampling (ROS) + 1D CNN
Skenario 4: Random Undersampling (RUS) + 1D CNN

Catatan Metodologi:
- Tidak mengubah file Orang A (klasifikasicnn.py & hasil_uas/).
- Split 80:20 (stratified, random_state=42) dilakukan SEBELUM scaling & resampling.
- MinMaxScaler di-fit HANYA pada training fit set, lalu di-transform ke validation & test set.
- Validation set (10% stratified dari training) dan test set (20%) TIDAK pernah di-resampling.
"""

import argparse
import gc
import json
import os
import platform
import random
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, label_binarize
from tensorflow.keras import callbacks, layers, models

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "covtype.csv"
ORANG_A_DIR = PROJECT_DIR / "hasil_uas"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "hasil_imbalanced"

TARGET_COL = "Cover_Type"
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.10
EPOCHS = 30
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
SAMPLING_STRATEGY = "auto"


def set_random_seed(seed: int = RANDOM_STATE) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def save_environment_info(output_dir: Path) -> None:
    gpus = tf.config.list_physical_devices("GPU")
    lines = [
        f"Python       : {sys.version.split()[0]}",
        f"Platform     : {platform.platform()}",
        f"CPU Count    : {os.cpu_count()}",
        f"GPU Devices  : {gpus if gpus else 'None (CPU only)'}",
        f"NumPy        : {np.__version__}",
        f"Pandas       : {pd.__version__}",
        f"TensorFlow   : {tf.__version__}",
        f"Joblib       : {joblib.__version__}",
    ]
    import imblearn
    import sklearn

    lines.append(f"Scikit-learn : {sklearn.__version__}")
    lines.append(f"Imbalanced-learn: {imblearn.__version__}")
    (output_dir / "environment_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_dataset(data_path: Path = DATA_PATH, sample_frac: float | None = None) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    if sample_frac is not None and 0 < sample_frac < 1.0:
        df = (
            df.groupby(TARGET_COL, group_keys=False)
            .apply(lambda g: g.sample(frac=sample_frac, random_state=RANDOM_STATE))
            .reset_index(drop=True)
        )
    return df


def check_missing_values(df: pd.DataFrame, target_col: str = TARGET_COL) -> tuple[pd.DataFrame, int]:
    total_missing = int(df.isnull().sum().sum())
    if total_missing > 0:
        df = df.dropna(subset=[target_col]).copy()
        for col in df.columns:
            if col == target_col or df[col].isnull().sum() == 0:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode(dropna=True)[0])
        df = df.reset_index(drop=True)
    return df, total_missing


def prepare_data(df: pd.DataFrame, target_col: str = TARGET_COL):
    X = df.drop(columns=[target_col]).copy()
    y_raw = df[target_col].copy()

    text_cols = [c for c in X.columns if X[c].dtype == "object"]
    if text_cols:
        enc = OrdinalEncoder()
        X[text_cols] = enc.fit_transform(X[text_cols])

    kelas_asli = np.sort(y_raw.unique())
    peta_kelas = {k: i for i, k in enumerate(kelas_asli)}
    y = y_raw.map(peta_kelas).astype("int32")
    return X, y, kelas_asli


def split_dataset(X: pd.DataFrame, y: pd.Series, seed: int = RANDOM_STATE):
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=seed, stratify=y
    )
    X_train_fit, X_val, y_train_fit, y_val = train_test_split(
        X_train_full, y_train_full, test_size=VAL_SIZE, random_state=seed, stratify=y_train_full
    )
    # Verifikasi tidak ada overlap indeks
    idx_tr = set(X_train_fit.index)
    idx_va = set(X_val.index)
    idx_te = set(X_test.index)
    assert idx_tr.isdisjoint(idx_va) and idx_tr.isdisjoint(idx_te) and idx_va.isdisjoint(idx_te), (
        "Terdeteksi overlap indeks antara train, validation, dan test!"
    )
    return X_train_fit, X_val, X_test, y_train_fit, y_val, y_test


def scale_features(X_train_fit: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame):
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_tr = scaler.fit_transform(X_train_fit.astype("float64")).astype("float32")
    X_va = scaler.transform(X_val.astype("float64")).astype("float32")
    X_te = scaler.transform(X_test.astype("float64")).astype("float32")
    return X_tr, X_va, X_te, scaler


def _distribution_df(y_arr: np.ndarray, kelas_asli: np.ndarray, baseline_counts: dict | None = None) -> pd.DataFrame:
    unique, counts = np.unique(y_arr, return_counts=True)
    count_map = dict(zip(unique, counts))
    total = int(len(y_arr))
    rows = []
    for idx, label in enumerate(kelas_asli):
        c = int(count_map.get(idx, 0))
        pct = (c / total * 100.0) if total > 0 else 0.0
        row = {
            "Kelas_Asli": int(label),
            "Label_Encoded": int(idx),
            "Jumlah_Sampel": c,
            "Persentase (%)": round(pct, 4),
        }
        if baseline_counts is not None:
            row["Selisih_vs_Sebelum"] = c - int(baseline_counts.get(idx, 0))
        rows.append(row)
    df = pd.DataFrame(rows)
    min_c = df["Jumlah_Sampel"].min()
    max_c = df["Jumlah_Sampel"].max()
    ir = round(float(max_c / min_c), 2) if min_c > 0 else float("inf")
    df["Imbalance_Ratio"] = ir
    df["Total_Sampel"] = total
    return df


def analyze_class_distribution(
    y_before: np.ndarray, y_ros: np.ndarray, y_rus: np.ndarray, kelas_asli: np.ndarray, output_dir: Path
):
    unique_b, counts_b = np.unique(y_before, return_counts=True)
    base_map = dict(zip(unique_b, counts_b))

    df_before = _distribution_df(y_before, kelas_asli)
    df_ros = _distribution_df(y_ros, kelas_asli, baseline_counts=base_map)
    df_rus = _distribution_df(y_rus, kelas_asli, baseline_counts=base_map)

    df_before.to_csv(output_dir / "distribusi_kelas_sebelum.csv", index=False)
    df_ros.to_csv(output_dir / "distribusi_kelas_ros.csv", index=False)
    df_rus.to_csv(output_dir / "distribusi_kelas_rus.csv", index=False)
    return df_before, df_ros, df_rus


def apply_random_oversampling(X_train: np.ndarray, y_train: np.ndarray, seed: int = RANDOM_STATE):
    t0 = time.perf_counter()
    ros = RandomOverSampler(sampling_strategy=SAMPLING_STRATEGY, random_state=seed)
    X_res, y_res = ros.fit_resample(X_train, y_train)
    elapsed = time.perf_counter() - t0
    return np.asarray(X_res, dtype="float32"), np.asarray(y_res, dtype="int32"), elapsed


def apply_random_undersampling(X_train: np.ndarray, y_train: np.ndarray, seed: int = RANDOM_STATE):
    t0 = time.perf_counter()
    rus = RandomUnderSampler(sampling_strategy=SAMPLING_STRATEGY, random_state=seed)
    X_res, y_res = rus.fit_resample(X_train, y_train)
    elapsed = time.perf_counter() - t0
    return np.asarray(X_res, dtype="float32"), np.asarray(y_res, dtype="int32"), elapsed


def reshape_cnn_input(X: np.ndarray) -> np.ndarray:
    return np.asarray(X, dtype="float32").reshape(-1, X.shape[1], 1)


def build_cnn_model(num_features: int, num_classes: int, learning_rate: float = LEARNING_RATE) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(num_features, 1)),
        layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
        layers.BatchNormalization(momentum=0.9),
        layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.2),
        layers.Conv1D(128, kernel_size=3, padding="same", activation="relu"),
        layers.BatchNormalization(momentum=0.9),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.2),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(
    model: tf.keras.Model,
    X_train_cnn: np.ndarray,
    y_train: np.ndarray,
    X_val_cnn: np.ndarray,
    y_val: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
):
    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
    ]
    t0 = time.perf_counter()
    history = model.fit(
        X_train_cnn,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val_cnn, y_val),
        callbacks=cb,
        verbose=2,
    )
    train_time = time.perf_counter() - t0
    return history, train_time


def evaluate_model(
    model: tf.keras.Model, X_test_cnn: np.ndarray, y_test: np.ndarray, kelas_asli: np.ndarray, batch_size: int = BATCH_SIZE
):
    t0 = time.perf_counter()
    proba = model.predict(X_test_cnn, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(proba, axis=1)
    pred_time = time.perf_counter() - t0

    t_eval = time.perf_counter()
    num_classes = len(kelas_asli)
    nama_kelas = [str(k) for k in kelas_asli]

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    proba_norm = proba / proba.sum(axis=1, keepdims=True)
    auc_macro = roc_auc_score(
        y_test, proba_norm, multi_class="ovr", average="macro", labels=list(range(num_classes))
    )
    auc_weighted = roc_auc_score(
        y_test, proba_norm, multi_class="ovr", average="weighted", labels=list(range(num_classes))
    )

    y_test_bin = label_binarize(y_test, classes=list(range(num_classes)))
    roc_data = {}
    auc_rows = []
    for i, label in enumerate(kelas_asli):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], proba_norm[:, i])
        roc_auc_i = float(auc(fpr, tpr))
        roc_data[int(label)] = (fpr, tpr, roc_auc_i)
        auc_rows.append({"Kelas_Asli": int(label), "ROC_AUC_OvR": round(roc_auc_i, 4)})
    auc_df = pd.DataFrame(auc_rows)

    cm = confusion_matrix(y_test, y_pred, labels=list(range(num_classes)))
    report_dict = classification_report(
        y_test, y_pred, target_names=nama_kelas, output_dict=True, zero_division=0
    )
    eval_time = time.perf_counter() - t_eval

    metrics = {
        "Akurasi": round(float(acc), 4),
        "Balanced Accuracy": round(float(bal_acc), 4),
        "Presisi (macro)": round(float(prec_macro), 4),
        "Recall (macro)": round(float(rec_macro), 4),
        "F1-score (macro)": round(float(f1_macro), 4),
        "Presisi (weighted)": round(float(prec_weighted), 4),
        "Recall (weighted)": round(float(rec_weighted), 4),
        "F1-score (weighted)": round(float(f1_weighted), 4),
        "AUC (OvR macro)": round(float(auc_macro), 4),
        "AUC (OvR weighted)": round(float(auc_weighted), 4),
    }
    return metrics, cm, report_dict, roc_data, auc_df, pred_time, eval_time


def plot_confusion_matrix(cm: np.ndarray, kelas_asli: np.ndarray, title: str, out_path: Path, normalize: bool = False):
    nama_kelas = [str(k) for k in kelas_asli]
    data = cm.astype("float") / cm.sum(axis=1, keepdims=True) if normalize else cm
    fmt = ".2f" if normalize else "d"

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", xticklabels=nama_kelas, yticklabels=nama_kelas, ax=ax)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title, fontsize=11, pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_training_history(history, title: str, out_path: Path):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax[0].plot(history.history["loss"], label="Train Loss", linewidth=1.8)
    ax[0].plot(history.history["val_loss"], label="Validation Loss", linewidth=1.8)
    ax[0].set_title("Kurva Loss")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(history.history["accuracy"], label="Train Accuracy", linewidth=1.8)
    ax[1].plot(history.history["val_accuracy"], label="Validation Accuracy", linewidth=1.8)
    ax[1].set_title("Kurva Akurasi")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Accuracy")
    ax[1].legend()
    ax[1].grid(alpha=0.3)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_class_distribution(df_before: pd.DataFrame, df_ros: pd.DataFrame, df_rus: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=False)
    configs = [
        (df_before, "Sebelum Resampling (Train Fit)", "#4C72B0"),
        (df_ros, "Setelah ROS (Skenario 3)", "#55A868"),
        (df_rus, "Setelah RUS (Skenario 4)", "#C44E52"),
    ]
    for ax, (df_sub, title, color) in zip(axes, configs):
        ax.bar(df_sub["Kelas_Asli"].astype(str), df_sub["Jumlah_Sampel"], color=color)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Kelas Cover_Type")
        ax.set_ylabel("Jumlah Sampel")
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(df_sub["Jumlah_Sampel"]):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7.5)
    fig.suptitle("Perbandingan Distribusi Kelas Training Sebelum dan Sesudah Resampling", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_classification_report(report_dict: dict, out_path: Path):
    df_rep = pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "Kelas/Rata-rata"})
    df_rep.to_csv(out_path, index=False)


def plot_roc_curve(roc_data: dict, auc_macro: float, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    all_fpr = np.unique(np.concatenate([v[0] for v in roc_data.values()]))
    mean_tpr = np.zeros_like(all_fpr)
    for label, (fpr, tpr, roc_auc_i) in roc_data.items():
        ax.plot(fpr, tpr, lw=1.4, alpha=0.8, label=f"Kelas {label} (AUC = {roc_auc_i:.4f})")
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= len(roc_data)
    ax.plot(all_fpr, mean_tpr, color="black", linestyle="--", lw=2.2, label=f"Macro-average (AUC = {auc_macro:.4f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.6)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_per_class_metrics(report_dict: dict, kelas_asli: np.ndarray, title: str, out_path: Path):
    labels = [str(k) for k in kelas_asli]
    prec = [report_dict[k]["precision"] for k in labels]
    rec = [report_dict[k]["recall"] for k in labels]
    f1 = [report_dict[k]["f1-score"] for k in labels]
    x = np.arange(len(labels))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.bar(x - w, prec, w, label="Precision", color="#4C72B0")
    ax.bar(x, rec, w, label="Recall", color="#55A868")
    ax.bar(x + w, f1, w, label="F1-score", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Kelas {k}" for k in labels])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Skor")
    ax.set_title(title, fontsize=11)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _run_single_scenario(
    scenario_num: int,
    scenario_name: str,
    resampling_method: str,
    X_train_res: np.ndarray,
    y_train_res: np.ndarray,
    X_val_cnn: np.ndarray,
    y_val: np.ndarray,
    X_test_cnn: np.ndarray,
    y_test: np.ndarray,
    kelas_asli: np.ndarray,
    resample_time: float,
    prep_time: float,
    output_dir: Path,
    epochs: int,
    batch_size: int,
) -> dict:
    print("\n" + "=" * 70)
    print(f"MENJALANKAN {scenario_name}")
    print("=" * 70)
    set_random_seed(RANDOM_STATE)
    tf.keras.backend.clear_session()

    X_tr_cnn = reshape_cnn_input(X_train_res)
    num_features = X_tr_cnn.shape[1]
    num_classes = len(kelas_asli)

    model = build_cnn_model(num_features, num_classes, LEARNING_RATE)
    history, train_time = train_model(model, X_tr_cnn, y_train_res, X_val_cnn, y_val, epochs=epochs, batch_size=batch_size)
    metrics, cm, report_dict, roc_data, auc_df, pred_time, eval_time = evaluate_model(
        model, X_test_cnn, y_test, kelas_asli, batch_size=batch_size
    )

    prefix = f"skenario_{scenario_num}"
    plot_confusion_matrix(cm, kelas_asli, f"Confusion Matrix - {scenario_name}", output_dir / f"{prefix}_confusion_matrix.png", normalize=False)
    plot_confusion_matrix(
        cm, kelas_asli, f"Normalized Confusion Matrix - {scenario_name}", output_dir / f"{prefix}_confusion_matrix_normalized.png", normalize=True
    )
    plot_training_history(history, scenario_name, output_dir / f"{prefix}_kurva_training.png")
    plot_roc_curve(roc_data, metrics["AUC (OvR macro)"], f"ROC Curve (OvR) - {scenario_name}", output_dir / f"{prefix}_roc_curve.png")
    plot_per_class_metrics(report_dict, kelas_asli, f"Metrik Per Kelas - {scenario_name}", output_dir / f"{prefix}_metrik_per_kelas.png")
    save_classification_report(report_dict, output_dir / f"{prefix}_classification_report.csv")
    auc_df.to_csv(output_dir / f"{prefix}_auc_per_kelas.csv", index=False)

    hist_df = pd.DataFrame(history.history)
    hist_df.insert(0, "epoch", range(1, len(hist_df) + 1))
    hist_df.to_csv(output_dir / f"{prefix}_training_history.csv", index=False)

    model.save(output_dir / f"model_{prefix}.keras")

    total_time = prep_time + resample_time + train_time + pred_time + eval_time
    timing = {
        "Skenario": scenario_name,
        "Waktu_Preprocessing_detik": round(prep_time, 4),
        "Waktu_Resampling_detik": round(resample_time, 4),
        "Waktu_Training_detik": round(train_time, 4),
        "Waktu_Inference_detik": round(pred_time, 4),
        "Waktu_Evaluasi_detik": round(eval_time, 4),
        "Total_Waktu_detik": round(total_time, 4),
        "Sampel_Training_Resampled": int(len(y_train_res)),
        "Epoch_Aktual": int(len(history.history["loss"])),
        "Batch_Size": int(batch_size),
        "Jumlah_Parameter_Model": int(model.count_params()),
    }
    with open(output_dir / f"{prefix}_waktu_komputasi.json", "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)

    result = {
        "Nomor_Skenario": scenario_num,
        "Skenario": scenario_name,
        "Feature_Selection": "Tidak Ada (54 fitur)",
        "Resampling_Method": resampling_method,
        "Jumlah_Fitur": int(num_features),
        "Jumlah_Sampel_Training": int(len(y_train_res)),
        **metrics,
        "Waktu_Training_detik": round(train_time, 2),
        "Waktu_Testing_detik": round(pred_time, 2),
        "Waktu_Resampling_detik": round(resample_time, 2),
        "Total_Waktu_detik": round(total_time, 2),
        "Epoch_Berjalan": int(len(history.history["loss"])),
        "Status_Eksperimen": "COMPLETED",
    }

    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return result


def run_scenario_3(ctx: dict) -> dict:
    return _run_single_scenario(
        scenario_num=3,
        scenario_name="Skenario 3 : Random Oversampling (ROS) + 1D CNN",
        resampling_method="RandomOverSampler (auto)",
        X_train_res=ctx["X_ros"],
        y_train_res=ctx["y_ros"],
        X_val_cnn=ctx["X_val_cnn"],
        y_val=ctx["y_val"],
        X_test_cnn=ctx["X_test_cnn"],
        y_test=ctx["y_test"],
        kelas_asli=ctx["kelas_asli"],
        resample_time=ctx["t_ros"],
        prep_time=ctx["prep_time"],
        output_dir=ctx["output_dir"],
        epochs=ctx["epochs"],
        batch_size=ctx["batch_size"],
    )


def run_scenario_4(ctx: dict) -> dict:
    return _run_single_scenario(
        scenario_num=4,
        scenario_name="Skenario 4 : Random Undersampling (RUS) + 1D CNN",
        resampling_method="RandomUnderSampler (auto)",
        X_train_res=ctx["X_rus"],
        y_train_res=ctx["y_rus"],
        X_val_cnn=ctx["X_val_cnn"],
        y_val=ctx["y_val"],
        X_test_cnn=ctx["X_test_cnn"],
        y_test=ctx["y_test"],
        kelas_asli=ctx["kelas_asli"],
        resample_time=ctx["t_rus"],
        prep_time=ctx["prep_time"],
        output_dir=ctx["output_dir"],
        epochs=ctx["epochs"],
        batch_size=ctx["batch_size"],
    )


def build_six_scenario_comparison(output_dir: Path, results_b: list[dict]) -> pd.DataFrame:
    rows = []
    # Baca Orang A (read-only)
    orang_a_json = ORANG_A_DIR / "rekap_hasil_skenario_1_2.json"
    if orang_a_json.exists():
        data_a = json.loads(orang_a_json.read_text(encoding="utf-8"))
        for idx, item in enumerate(data_a, start=1):
            rows.append({
                "Nomor_Skenario": idx,
                "Skenario": item.get("Skenario"),
                "Feature_Selection": "Tidak Ada" if idx == 1 else "PCA (25 komponen)",
                "Resampling_Method": "Tidak Ada",
                "Jumlah_Fitur": item.get("Jumlah Fitur"),
                "Jumlah_Sampel_Training": 464809,
                "Akurasi": item.get("Akurasi"),
                "Balanced_Accuracy": None,
                "Presisi (macro)": item.get("Presisi (macro)"),
                "Recall (macro)": item.get("Recall (macro)"),
                "F1-score (macro)": None,
                "F1-score (weighted)": None,
                "Waktu_Training_detik": item.get("Waktu Training (detik)"),
                "Total_Waktu_detik": item.get("Waktu Training (detik)"),
                "Status_Eksperimen": "COMPLETED (Orang A)",
            })

    for r in results_b:
        rows.append({
            "Nomor_Skenario": r["Nomor_Skenario"],
            "Skenario": r["Skenario"],
            "Feature_Selection": r["Feature_Selection"],
            "Resampling_Method": r["Resampling_Method"],
            "Jumlah_Fitur": r["Jumlah_Fitur"],
            "Jumlah_Sampel_Training": r["Jumlah_Sampel_Training"],
            "Akurasi": r["Akurasi"],
            "Balanced_Accuracy": r["Balanced Accuracy"],
            "Presisi (macro)": r["Presisi (macro)"],
            "Recall (macro)": r["Recall (macro)"],
            "F1-score (macro)": r["F1-score (macro)"],
            "F1-score (weighted)": r["F1-score (weighted)"],
            "Waktu_Training_detik": r["Waktu_Training_detik"],
            "Total_Waktu_detik": r["Total_Waktu_detik"],
            "Status_Eksperimen": r["Status_Eksperimen"],
        })

    # Placeholder Orang C (Skenario 5 & 6)
    for num, name, resamp in [
        (5, "Skenario 5 : Chi-square + ROS + 1D CNN", "RandomOverSampler"),
        (6, "Skenario 6 : Chi-square + RUS + 1D CNN", "RandomUnderSampler"),
    ]:
        rows.append({
            "Nomor_Skenario": num,
            "Skenario": name,
            "Feature_Selection": "Chi-square",
            "Resampling_Method": resamp,
            "Jumlah_Fitur": None,
            "Jumlah_Sampel_Training": None,
            "Akurasi": None,
            "Balanced_Accuracy": None,
            "Presisi (macro)": None,
            "Recall (macro)": None,
            "F1-score (macro)": None,
            "F1-score (weighted)": None,
            "Waktu_Training_detik": None,
            "Total_Waktu_detik": None,
            "Status_Eksperimen": "PENDING",
        })

    df_comp = pd.DataFrame(rows).sort_values("Nomor_Skenario").reset_index(drop=True)
    df_comp.to_csv(output_dir / "perbandingan_skenario_1_6.csv", index=False)
    return df_comp


def plot_comparison_1_3_4(df_comp: pd.DataFrame, out_path: Path):
    sub = df_comp[df_comp["Nomor_Skenario"].isin([1, 3, 4])].copy()
    if sub.empty:
        return
    labels = [f"Skenario {n}" for n in sub["Nomor_Skenario"]]
    x = np.arange(len(labels))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].bar(x - width, sub["Akurasi"].fillna(0), width, label="Akurasi", color="#4C72B0")
    axes[0].bar(x, sub["Presisi (macro)"].fillna(0), width, label="Presisi (macro)", color="#55A868")
    axes[0].bar(x + width, sub["Recall (macro)"].fillna(0), width, label="Recall (macro)", color="#C44E52")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Perbandingan Metrik Skenario 1 vs 3 vs 4")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(labels, sub["Waktu_Training_detik"].fillna(0), color=["#4C72B0", "#55A868", "#C44E52"])
    axes[1].set_title("Perbandingan Waktu Training (detik)")
    axes[1].set_ylabel("Detik")
    axes[1].grid(axis="y", alpha=0.3)
    for i, v in enumerate(sub["Waktu_Training_detik"].fillna(0)):
        axes[1].text(i, v, f"{v:.1f}s", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_experiment_results(results_b: list[dict], output_dir: Path):
    rekap_df = pd.DataFrame(results_b)
    rekap_df.to_csv(output_dir / "rekap_hasil_imbalanced.csv", index=False)
    with open(output_dir / "rekap_hasil_imbalanced.json", "w", encoding="utf-8") as f:
        json.dump(results_b, f, indent=2, ensure_ascii=False)

    df_comp = build_six_scenario_comparison(output_dir, results_b)
    plot_comparison_1_3_4(df_comp, output_dir / "perbandingan_skenario_1_3_4.png")


def parse_args():
    parser = argparse.ArgumentParser(description="Orang B: 1D CNN Imbalanced Classification (Skenario 3 & 4)")
    parser.add_argument("--scenario", choices=["3", "4", "both"], default="both", help="Pilih skenario yang dijalankan")
    parser.add_argument("--smoke-test", action="store_true", help="Jalankan smoke test ringan pada subfolder terpisah")
    parser.add_argument("--update-comparison", action="store_true", help="Perbarui tabel perbandingan tanpa training ulang")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = DEFAULT_OUTPUT_DIR / "smoke_test" if args.smoke_test else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.update_comparison:
        rekap_json = output_dir / "rekap_hasil_imbalanced.json"
        results_b = json.loads(rekap_json.read_text(encoding="utf-8")) if rekap_json.exists() else []
        save_experiment_results(results_b, output_dir)
        print(f"Tabel perbandingan diperbarui di: {output_dir / 'perbandingan_skenario_1_6.csv'}")
        return

    set_random_seed(RANDOM_STATE)
    save_environment_info(output_dir)

    sample_frac = 0.02 if args.smoke_test else None
    epochs = 2 if args.smoke_test else EPOCHS
    batch_size = 256 if args.smoke_test else BATCH_SIZE

    t_prep0 = time.perf_counter()
    df = load_dataset(DATA_PATH, sample_frac=sample_frac)
    df, missing_count = check_missing_values(df, TARGET_COL)
    X, y, kelas_asli = prepare_data(df, TARGET_COL)
    X_train_fit, X_val, X_test, y_train_fit, y_val, y_test = split_dataset(X, y, RANDOM_STATE)
    X_tr_scaled, X_va_scaled, X_te_scaled, scaler = scale_features(X_train_fit, X_val, X_test)
    prep_time = time.perf_counter() - t_prep0

    joblib.dump(scaler, output_dir / "minmax_scaler_orang_b.joblib")

    y_tr_arr = np.asarray(y_train_fit, dtype="int32")
    y_va_arr = np.asarray(y_val, dtype="int32")
    y_te_arr = np.asarray(y_test, dtype="int32")

    X_ros, y_ros, t_ros = apply_random_oversampling(X_tr_scaled, y_tr_arr, RANDOM_STATE)
    X_rus, y_rus, t_rus = apply_random_undersampling(X_tr_scaled, y_tr_arr, RANDOM_STATE)

    df_before, df_ros, df_rus = analyze_class_distribution(y_tr_arr, y_ros, y_rus, kelas_asli, output_dir)
    plot_class_distribution(df_before, df_ros, df_rus, output_dir / "perbandingan_distribusi_kelas.png")

    config = {
        "mode": "smoke_test" if args.smoke_test else "full_experiment",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "val_size": VAL_SIZE,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": LEARNING_RATE,
        "sampling_strategy": SAMPLING_STRATEGY,
        "missing_values_awal": missing_count,
        "train_fit_samples": int(len(y_tr_arr)),
        "val_samples": int(len(y_va_arr)),
        "test_samples": int(len(y_te_arr)),
    }
    with open(output_dir / "konfigurasi_eksperimen.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    ctx = {
        "X_ros": X_ros,
        "y_ros": y_ros,
        "t_ros": t_ros,
        "X_rus": X_rus,
        "y_rus": y_rus,
        "t_rus": t_rus,
        "X_val_cnn": reshape_cnn_input(X_va_scaled),
        "y_val": y_va_arr,
        "X_test_cnn": reshape_cnn_input(X_te_scaled),
        "y_test": y_te_arr,
        "kelas_asli": kelas_asli,
        "prep_time": prep_time,
        "output_dir": output_dir,
        "epochs": epochs,
        "batch_size": batch_size,
    }

    results_b = []
    if args.scenario in ("3", "both"):
        results_b.append(run_scenario_3(ctx))
    if args.scenario in ("4", "both"):
        results_b.append(run_scenario_4(ctx))

    save_experiment_results(results_b, output_dir)
    print("\nEksperimen Orang B selesai. Output tersimpan di:", output_dir)


if __name__ == "__main__":
    main()
