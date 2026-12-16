# Audit Baseline Orang A — `UAS_KLASIFIKASICNN`

## 1. Status Repository Git & Environment
- **Root Repository**: `C:/Users/Shima/MLKelompok4`
- **Branch Aktif**: `main` (`origin/main` = `https://github.com/seikozu/MLKelompok4.git`)
- **Git LFS**: Aktif untuk `UAS_KLASIFIKASICNN/covtype.csv` (`75.17 MB`, aktual ada di workspace, bukan pointer) dan `UAS_KLASIFIKASICNN/hasil_uas/hasil_preprocessing.csv` (`165.28 MB`).
- **Python Environment**: `.venv` Python `3.10.6` (Windows 10/11, 12 CPU cores, ~16 GB RAM).
- **Library Awal**: `numpy 2.2.6`, `pandas 2.3.3`, `scikit-learn 1.7.2`, `matplotlib 3.10.9`, `seaborn 0.13.2`, `joblib 1.6.0`. `imbalanced-learn` dan `tensorflow` belum terpasang pada `.venv` saat audit awal sehingga perlu dipasang.

---

## 2. Konfigurasi Baseline Orang A (`klasifikasicnn.py`)

| Komponen | Konfigurasi Aktual Orang A |
|---|---|
| **Dataset** | `covtype.csv` (Forest Cover Type), 54 fitur + 1 target (`Cover_Type`) |
| **Target & Kelas** | `Cover_Type` (7 kelas: `1..7`), di-mapping ke `0..6` (`int32`) |
| **Missing Value** | Dicek dengan threshold `5.0%` (numerik: hapus `<5%` / mean `>=5%`; kategorik: hapus `<5%` / modus `>=5%`) |
| **Duplikasi** | Tidak ada penghapusan duplikasi pada `klasifikasicnn.py` |
| **Scaling & Encoding** | `MinMaxScaler(feature_range=(0, 1))` (`float32`); `OrdinalEncoder` jika ada kolom teks |
| **Split Data** | `train_test_split(..., test_size=0.20, random_state=42, stratify=y)` |
| **Random Seed** | `RANDOM_STATE = 42` (`os.environ["PYTHONHASHSEED"]`, `random`, `numpy`, `tf.keras.utils.set_random_seed`) |
| **Validation Split** | `validation_split=0.10` pada `model.fit(...)` (diambil dari 10% akhir array training) |
| **Input Shape 1D CNN** | `(jumlah_fitur, 1)` → `(54, 1)` untuk Skenario 1 |
| **Arsitektur 1D CNN** | `Conv1D(64, k=3, same, relu)` → `BatchNorm(0.9)` → `Conv1D(64, k=3, same, relu)` → `MaxPool1D(2)` → `Dropout(0.2)` → `Conv1D(128, k=3, same, relu)` → `BatchNorm(0.9)` → `MaxPool1D(2)` → `Dropout(0.2)` → `Flatten()` → `Dense(256, relu)` → `Dropout(0.3)` → `Dense(7, softmax)` |
| **Optimizer & LR** | `Adam(learning_rate=1e-3)` |
| **Loss & Metrics** | `sparse_categorical_crossentropy`, `metrics=["accuracy"]` |
| **Batch Size & Epoch** | `BATCH_SIZE = 1024`, `EPOCHS = 30` |
| **Callbacks** | `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)` dan `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)` |
| **Hyperparameter Tuning** | Tidak ada grid/random search; hyperparameter tetap |
| **Evaluasi** | `accuracy`, `precision(macro/weighted)`, `recall(macro/weighted)`, `roc_auc_score(OvR macro)`, `confusion_matrix`, `classification_report` |
| **Pencatatan Waktu** | `time.perf_counter()` untuk training, testing, dan PCA |
| **Output** | `hasil_uas/rekap_hasil_skenario_1_2.csv`, `rekap_hasil_skenario_1_2.json`, `skenario_{1,2}_confusion_matrix.png`, `skenario_{1,2}_kurva_training.png` |

---

## 3. Temuan Metodologi & Ketidaksesuaian

1. **Ketidaksesuaian Skenario 2 (Chi-Square vs PCA)**:
   - Pada pembagian tugas kelompok, Skenario 2 disebut menggunakan **Chi-square**. Namun pada implementasi aktual di `klasifikasicnn.py` (`skenario_2`), Orang A menggunakan **PCA (`n_components=0.95` → 25 komponen)** dan menyimpan `hasil_uas/pca_skenario2.joblib`. Tidak ada implementasi Chi-square di `klasifikasicnn.py`.
2. **Potensi Data Leakage pada `MinMaxScaler` Orang A**:
   - Pada `klasifikasicnn.py`, fungsi `lakukan_minmax_scaler()` melakukan `scaler.fit_transform(X)` **pada keseluruhan dataset sebelum `train_test_split`**. Hal ini menyebabkan statistik min/max dari data testing ikut memengaruhi scaling data training.
   - **Keputusan untuk Orang B**: Sesuai aturan *pencegahan data leakage* dan larangan mengubah file Orang A, implementasi Orang B (`klasifikasicnn_imbalanced.py`) melakukan `train_test_split` terlebih dahulu, kemudian `MinMaxScaler` di-**fit hanya pada training set** dan di-`transform` pada validation set serta testing set. Perbedaan protokol ini dicatat secara eksplisit dalam laporan agar perbandingan tetap transparan.
3. **Validation Split vs Resampling**:
   - Pada `klasifikasicnn.py`, `model.fit(..., validation_split=0.10)` mengambil 10% terakhir dari `X_train` tanpa stratifikasi ulang dan jika diterapkan setelah oversampling akan memasukkan sampel duplikat ke validation set. Oleh karena itu, pada Orang B, `validation_split` dipisahkan secara eksplisit (`train_test_split(..., test_size=0.10, stratify=y_train, random_state=42)`) **sebelum** ROS/RUS sehingga validation set dan testing set tetap asli (tidak di-resampling).
