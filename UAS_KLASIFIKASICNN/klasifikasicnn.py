# -*- coding: utf-8 -*-
"""
UAS PRAKTIKUM MACHINE LEARNING 2026/2027
BAGIAN II : Klasifikasi dengan Deep Learning (CNN)
Dataset   : Dataset B (Forest Cover Type / covtype.csv)

Skenario yang dikerjakan di file ini:
  Skenario 1 (Baseline) : Cek Missing Value -> MinMaxScaler -> CNN -> Evaluasi
  Skenario 2            : Cek Missing Value -> MinMaxScaler -> PCA -> CNN -> Evaluasi

Alur kerja:
  1. Preprocessing (Missing Value + MinMaxScaler) dijalankan SATU KALI,
     hasilnya disimpan (hasil_preprocessing) lalu dipakai ulang oleh tiap skenario.
  2. Split data 80% training : 20% testing (stratified, random_state sama
     untuk semua skenario agar perbandingan adil).
  3. Setiap skenario melanjutkan dari hasil preprocessing sesuai kebutuhannya.
"""

import os
import time
import json
import random
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")  # aman dijalankan tanpa tampilan GUI (server / Colab)
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

warnings.filterwarnings("ignore")

# =============================================================================
# KONFIGURASI
# =============================================================================
DATA_PATH = "covtype.csv"          
TARGET_COL = "Cover_Type"          
OUTPUT_DIR = "hasil_uas"          

RANDOM_STATE = 42
TEST_SIZE = 0.20                   
MISSING_THRESHOLD = 5.0            

PCA_VARIANCE = 0.95                

EPOCHS = 30                        
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.10           

SAMPLE_FRAC = None                 
SAVE_PREPROCESSED = True           


def set_seed(seed=RANDOM_STATE):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# =============================================================================
# 1. PREPROCESSING : CEK & HANDLING MISSING VALUE
# =============================================================================
def identifikasi_tipe_kolom(df, target_col):
    """
    Pisahkan kolom fitur menjadi numerik dan kategorik.
      - Kategorik : bertipe object/category/bool ATAU kolom biner {0,1}
                    (pada covtype: Wilderness_Area1-4 dan Soil_Type1-40
                    adalah hasil one-hot encoding, sehingga dianggap kategorik)
      - Numerik   : kolom angka lainnya
    """
    fitur = [c for c in df.columns if c != target_col]
    kolom_kat, kolom_num = [], []
    for c in fitur:
        if df[c].dtype == "object" or str(df[c].dtype) in ("category", "bool"):
            kolom_kat.append(c)
        else:
            nilai_unik = set(df[c].dropna().unique())
            if nilai_unik.issubset({0, 1}) and len(nilai_unik) > 0:
                kolom_kat.append(c)
            else:
                kolom_num.append(c)
    return kolom_num, kolom_kat


def tangani_missing_value(df, target_col, threshold=MISSING_THRESHOLD):
    """
    Cek + handling missing value dengan aturan:
      Numerik  : missing < 5%  -> hapus baris
                 missing >= 5% -> isi dengan rata-rata (mean)
      Kategorik: missing < 5%  -> hapus baris
                 missing >= 5% -> isi dengan modus
    Persentase dihitung terhadap TOTAL data awal (sebelum ada baris yang dihapus).
    Baris dengan target kosong selalu dihapus (target tidak boleh diimputasi).
    """
    print("=" * 70)
    print("TAHAP 1 : CEK & HANDLING MISSING VALUE")
    print("=" * 70)

    df = df.copy()
    total_awal = len(df)
    kolom_num, kolom_kat = identifikasi_tipe_kolom(df, target_col)
    print(f"Total data awal  : {total_awal} baris, {df.shape[1]} kolom")
    print(f"Kolom numerik    : {len(kolom_num)}")
    print(f"Kolom kategorik  : {len(kolom_kat)}")

    # --- cek missing value ---------------------------------------------------
    jumlah_missing = df.isnull().sum()
    persen_missing = jumlah_missing / total_awal * 100
    laporan = pd.DataFrame({
        "tipe": ["target" if c == target_col else
                 ("numerik" if c in kolom_num else "kategorik") for c in df.columns],
        "jumlah_missing": jumlah_missing.values,
        "persen_missing": persen_missing.values,
    }, index=df.columns)
    kolom_bermasalah = laporan[laporan["jumlah_missing"] > 0]

    if kolom_bermasalah.empty:
        print("\nHasil cek: TIDAK ADA missing value pada dataset.")
        return df, laporan

    print("\nKolom yang memiliki missing value:")
    print(kolom_bermasalah.to_string())

    # --- target kosong -> hapus baris ---------------------------------------
    if df[target_col].isnull().any():
        n = int(df[target_col].isnull().sum())
        df = df.dropna(subset=[target_col])
        print(f"\n[TARGET] {n} baris dengan target kosong dihapus.")

    # --- kolom fitur ---------------------------------------------------------
    kolom_hapus_baris, kolom_isi_mean, kolom_isi_modus = [], [], []
    for c in kolom_num + kolom_kat:
        pct = persen_missing[c]
        if jumlah_missing[c] == 0:
            continue
        if pct < threshold:
            kolom_hapus_baris.append(c)
        elif c in kolom_num:
            kolom_isi_mean.append(c)
        else:
            kolom_isi_modus.append(c)

    # a) missing < 5%  -> hapus baris
    if kolom_hapus_baris:
        sebelum = len(df)
        df = df.dropna(subset=kolom_hapus_baris)
        print(f"\n[HAPUS BARIS] kolom {kolom_hapus_baris}")
        print(f"              {sebelum - len(df)} baris dihapus")

    # b) missing >= 5% numerik -> mean
    for c in kolom_isi_mean:
        nilai = df[c].mean()
        df[c] = df[c].fillna(nilai)
        print(f"[ISI MEAN ]   {c}: diisi dengan rata-rata = {nilai:.4f}")

    # c) missing >= 5% kategorik -> modus
    for c in kolom_isi_modus:
        nilai = df[c].mode(dropna=True)[0]
        df[c] = df[c].fillna(nilai)
        print(f"[ISI MODUS]   {c}: diisi dengan modus = {nilai}")

    df = df.reset_index(drop=True)
    print(f"\nSisa data setelah handling missing value: {len(df)} baris")
    print(f"Missing value tersisa: {int(df.isnull().sum().sum())}")
    return df, laporan


# =============================================================================
# 2. PREPROCESSING : MINMAXSCALER
# =============================================================================
def lakukan_minmax_scaler(df, target_col):
    """
    Handling skala fitur dengan MinMaxScaler (rentang 0-1).
    Jika ada kolom kategorik bertipe teks, di-encode ke angka dulu (OrdinalEncoder)
    supaya bisa diskalakan. Target dikodekan menjadi 0..K-1 untuk CNN (softmax).
    """
    print("\n" + "=" * 70)
    print("TAHAP 2 : MINMAXSCALER")
    print("=" * 70)

    X = df.drop(columns=[target_col]).copy()
    y_asli = df[target_col].copy()

    # encode kolom teks (jika ada)
    kolom_teks = [c for c in X.columns if X[c].dtype == "object"]
    encoder = None
    if kolom_teks:
        encoder = OrdinalEncoder()
        X[kolom_teks] = encoder.fit_transform(X[kolom_teks])
        print(f"Kolom teks di-encode: {kolom_teks}")

    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X.astype("float64")),
        columns=X.columns,
    ).astype("float32")

    # target -> 0..K-1
    kelas_asli = np.sort(y_asli.unique())
    peta_kelas = {k: i for i, k in enumerate(kelas_asli)}
    y = y_asli.map(peta_kelas).astype("int32")

    print(f"Rentang setelah scaling: min={X_scaled.min().min():.2f}, "
          f"max={X_scaled.max().max():.2f}")
    print(f"Jumlah fitur : {X_scaled.shape[1]}")
    print(f"Jumlah kelas : {len(kelas_asli)}  -> {kelas_asli.tolist()}")
    print("Distribusi kelas (data keseluruhan):")
    print(y_asli.value_counts().sort_index().to_string())

    return X_scaled, y, scaler, encoder, kelas_asli


def preprocessing(df, target_col):
    """Cek Missing Value -> MinMaxScaler. Dijalankan SEKALI, hasilnya disimpan."""
    df_bersih, laporan_missing = tangani_missing_value(df, target_col)
    X_scaled, y, scaler, encoder, kelas_asli = lakukan_minmax_scaler(df_bersih, target_col)

    hasil_preprocessing = {
        "X": X_scaled,
        "y": y,
        "scaler": scaler,
        "encoder": encoder,
        "kelas_asli": kelas_asli,
        "laporan_missing": laporan_missing,
    }

    if SAVE_PREPROCESSED:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        laporan_missing.to_csv(os.path.join(OUTPUT_DIR, "laporan_missing_value.csv"))
        joblib.dump(scaler, os.path.join(OUTPUT_DIR, "minmax_scaler.joblib"))
        hasil = X_scaled.copy()
        hasil[target_col] = y.values
        hasil.to_parquet(os.path.join(OUTPUT_DIR, "hasil_preprocessing.parquet")) \
            if _punya_parquet() else \
            hasil.to_csv(os.path.join(OUTPUT_DIR, "hasil_preprocessing.csv"), index=False)
        print(f"\nHasil preprocessing disimpan di folder '{OUTPUT_DIR}/'")
    return hasil_preprocessing


def _punya_parquet():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        try:
            import fastparquet  # noqa: F401
            return True
        except ImportError:
            return False


# =============================================================================
# 3. MODEL CNN (1D-CNN untuk data tabular)
# =============================================================================
def bangun_cnn(jumlah_fitur, jumlah_kelas):
    """
    CNN 1 dimensi: setiap fitur diperlakukan sebagai 'posisi' pada deret,
    dengan 1 channel. Input shape = (jumlah_fitur, 1).
    """
    model = models.Sequential([
        layers.Input(shape=(jumlah_fitur, 1)),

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
        layers.Dense(jumlah_kelas, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# =============================================================================
# 4. TRAINING + EVALUASI
# =============================================================================
def latih_dan_evaluasi(nama_skenario, X_train, X_test, y_train, y_test, kelas_asli):
    """
    Melatih CNN dan mengevaluasi: Akurasi, Presisi, Recall, AUC/ROC,
    waktu training & waktu testing.
    """
    print("\n" + "=" * 70)
    print(f"TRAINING & EVALUASI : {nama_skenario}")
    print("=" * 70)

    set_seed()
    tf.keras.backend.clear_session()

    jumlah_fitur = X_train.shape[1]
    jumlah_kelas = len(kelas_asli)

    # reshape ke (sampel, fitur, 1) sebagai input Conv1D
    Xtr = np.asarray(X_train, dtype="float32").reshape(-1, jumlah_fitur, 1)
    Xte = np.asarray(X_test, dtype="float32").reshape(-1, jumlah_fitur, 1)
    ytr = np.asarray(y_train)
    yte = np.asarray(y_test)

    print(f"Data training : {Xtr.shape} | Data testing : {Xte.shape}")

    model = bangun_cnn(jumlah_fitur, jumlah_kelas)
    model.summary()

    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=2, min_lr=1e-5, verbose=1),
    ]

    # ---- waktu training -----------------------------------------------------
    t0 = time.perf_counter()
    history = model.fit(
        Xtr, ytr,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=cb,
        verbose=2,
    )
    waktu_training = time.perf_counter() - t0

    # ---- waktu testing (prediksi data uji) ----------------------------------
    t0 = time.perf_counter()
    proba = model.predict(Xte, batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(proba, axis=1)
    waktu_testing = time.perf_counter() - t0

    # ---- metrik --------------------------------------------------------------
    akurasi = accuracy_score(yte, y_pred)
    presisi = precision_score(yte, y_pred, average="macro", zero_division=0)
    recall = recall_score(yte, y_pred, average="macro", zero_division=0)
    presisi_w = precision_score(yte, y_pred, average="weighted", zero_division=0)
    recall_w = recall_score(yte, y_pred, average="weighted", zero_division=0)

    proba_norm = proba / proba.sum(axis=1, keepdims=True)  # jaga-jaga pembulatan
    auc = roc_auc_score(yte, proba_norm, multi_class="ovr", average="macro",
                        labels=list(range(jumlah_kelas)))

    nama_kelas = [str(k) for k in kelas_asli]
    print("\n--- HASIL EVALUASI ---")
    print(f"Akurasi            : {akurasi:.4f} ({akurasi * 100:.2f}%)")
    print(f"Presisi (macro)    : {presisi:.4f}")
    print(f"Recall  (macro)    : {recall:.4f}")
    print(f"Presisi (weighted) : {presisi_w:.4f}")
    print(f"Recall  (weighted) : {recall_w:.4f}")
    print(f"AUC ROC (OvR macro): {auc:.4f}")
    print(f"Waktu training     : {waktu_training:.2f} detik")
    print(f"Waktu testing      : {waktu_testing:.2f} detik")
    print(f"Target akurasi > 85%: {'TERCAPAI' if akurasi > 0.85 else 'BELUM TERCAPAI'}")
    print("\nClassification report:")
    print(classification_report(yte, y_pred, target_names=nama_kelas, zero_division=0))

    simpan_grafik(nama_skenario, history, confusion_matrix(yte, y_pred), nama_kelas)

    return {
        "Skenario": nama_skenario,
        "Jumlah Fitur": jumlah_fitur,
        "Akurasi": round(akurasi, 4),
        "Presisi (macro)": round(presisi, 4),
        "Recall (macro)": round(recall, 4),
        "Presisi (weighted)": round(presisi_w, 4),
        "Recall (weighted)": round(recall_w, 4),
        "AUC (OvR macro)": round(auc, 4),
        "Waktu Training (detik)": round(waktu_training, 2),
        "Waktu Testing (detik)": round(waktu_testing, 2),
        "Epoch Berjalan": len(history.history["loss"]),
    }


def simpan_grafik(nama_skenario, history, cm, nama_kelas):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    kode = nama_skenario.split(":")[0].strip().lower().replace(" ", "_")

    # kurva training
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history.history["loss"], label="train")
    ax[0].plot(history.history["val_loss"], label="validasi")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(history.history["accuracy"], label="train")
    ax[1].plot(history.history["val_accuracy"], label="validasi")
    ax[1].set_title("Akurasi"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    fig.suptitle(nama_skenario)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f"{kode}_kurva_training.png"), dpi=150)
    plt.close(fig)

    # confusion matrix
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(nama_kelas))); ax.set_xticklabels(nama_kelas)
    ax.set_yticks(range(len(nama_kelas))); ax.set_yticklabels(nama_kelas)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix - {nama_skenario}", fontsize=10)
    batas = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > batas else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f"{kode}_confusion_matrix.png"), dpi=150)
    plt.close(fig)


# =============================================================================
# 5. SKENARIO
# =============================================================================
def skenario_1(X_train, X_test, y_train, y_test, kelas_asli):
    """Skenario 1 (Baseline): Cek Missing Value -> MinMaxScaler -> CNN -> Evaluasi."""
    return latih_dan_evaluasi(
        "Skenario 1 : Baseline (MinMaxScaler + CNN)",
        X_train, X_test, y_train, y_test, kelas_asli,
    )


def skenario_2(X_train, X_test, y_train, y_test, kelas_asli):
    """
    Skenario 2: Cek Missing Value -> MinMaxScaler -> Ekstraksi Fitur (PCA) -> CNN -> Evaluasi.
    PCA di-fit HANYA pada data training, lalu diterapkan ke data testing
    (mencegah kebocoran data / data leakage).
    """
    print("\n" + "=" * 70)
    print("EKSTRAKSI FITUR : PCA")
    print("=" * 70)
    pca = PCA(n_components=PCA_VARIANCE, random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    Xtr_pca = pca.fit_transform(X_train)
    Xte_pca = pca.transform(X_test)
    waktu_pca = time.perf_counter() - t0

    print(f"Fitur sebelum PCA : {X_train.shape[1]}")
    print(f"Fitur setelah PCA : {pca.n_components_} "
          f"(variansi terjaga {pca.explained_variance_ratio_.sum() * 100:.2f}%)")
    print(f"Waktu proses PCA  : {waktu_pca:.2f} detik")
    joblib.dump(pca, os.path.join(OUTPUT_DIR, "pca_skenario2.joblib"))

    hasil = latih_dan_evaluasi(
        f"Skenario 2 : Ekstraksi Fitur PCA ({pca.n_components_} komponen) + CNN",
        Xtr_pca, Xte_pca, y_train, y_test, kelas_asli,
    )
    hasil["Waktu PCA (detik)"] = round(waktu_pca, 2)
    return hasil


# =============================================================================
# MAIN
# =============================================================================
def main():
    set_seed()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- load data -------------------------------------------------------------
    print(f"Membaca dataset: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    if SAMPLE_FRAC:
        df = df.sample(frac=SAMPLE_FRAC, random_state=RANDOM_STATE).reset_index(drop=True)
        print(f"[MODE UJI COBA] memakai {SAMPLE_FRAC * 100:.0f}% data")
    print(f"Ukuran dataset: {df.shape}")

    # --- preprocessing: SEKALI saja, hasilnya dipakai ulang tiap skenario -------
    hasil_preprocessing = preprocessing(df, TARGET_COL)
    X = hasil_preprocessing["X"]
    y = hasil_preprocessing["y"]
    kelas_asli = hasil_preprocessing["kelas_asli"]

    # --- split 80:20 (sama untuk seluruh skenario) -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print("\n" + "=" * 70)
    print("SPLIT DATA (80% training : 20% testing, stratified)")
    print("=" * 70)
    print(f"Training : {X_train.shape[0]} baris")
    print(f"Testing  : {X_test.shape[0]} baris")

    # --- jalankan skenario (masing-masing memakai salinan hasil preprocessing) --
    semua_hasil = []
    semua_hasil.append(skenario_1(X_train.copy(), X_test.copy(), y_train, y_test, kelas_asli))
    semua_hasil.append(skenario_2(X_train.copy(), X_test.copy(), y_train, y_test, kelas_asli))

    # --- rekap ------------------------------------------------------------------
    rekap = pd.DataFrame(semua_hasil)
    rekap.to_csv(os.path.join(OUTPUT_DIR, "rekap_hasil_skenario_1_2.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "rekap_hasil_skenario_1_2.json"), "w", encoding="utf-8") as f:
        json.dump(semua_hasil, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("REKAP HASIL SKENARIO 1 & 2")
    print("=" * 70)
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(rekap.T.to_string(header=False))
    print(f"\nSemua output tersimpan di folder '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()