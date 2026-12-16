# LAPORAN ORANG B — 1D CNN IMBALANCED CLASSIFICATION (SKENARIO 3 & 4)

## 1. Permasalahan Ketidakseimbangan Kelas
Berdasarkan pemeriksaan aktual pada `covtype.csv` (`581.012` baris, `54` fitur, `0` missing value) dan split `TrainFit` (`418.328` baris, 72% dari total data), distribusi kelas `Cover_Type` sangat tidak seimbang:
- **Kelas Mayoritas**: Kelas `2` (`203.976` sampel / `48,76%`) dan Kelas `1` (`152.525` sampel / `36,46%`).
- **Kelas Minoritas**: Kelas `4` (`1.978` sampel / `0,47%`) dan Kelas `5` (`6.835` sampel / `1,63%`).
- **Imbalance Ratio**: `103,12` (kelas terbesar dibagi kelas terkecil).

## 2. Implementasi Random Oversampling (Skenario 3)
- Menggunakan `RandomOverSampler(sampling_strategy="auto", random_state=42)` **hanya pada `TrainFit`** setelah `MinMaxScaler` di-fit pada `TrainFit`.
- **Hasil Resampling**: Jumlah sampel meningkat dari `418.328` menjadi `1.427.832` (`203.976` sampel per kelas, rasio `1,0`, waktu proses `0,99` detik).
- Validation set (`46.481`) dan testing set (`116.203`) tetap asli tanpa resampling.

## 3. Implementasi Random Undersampling (Skenario 4)
- Menggunakan `RandomUnderSampler(sampling_strategy="auto", random_state=42)` **hanya pada `TrainFit`**.
- **Hasil Resampling**: Jumlah sampel berkurang dari `418.328` menjadi `13.846` (`1.978` sampel per kelas, rasio `1,0`, waktu proses `0,12` detik).

## 4. Hasil Skenario 3 & 5. Hasil Skenario 4
- **Status**: `PENDING` — Training model 1D CNN belum dapat dijalankan pada environment ini karena unduhan paket `tensorflow` (`374.8 MB`) terhenti pada jaringan.
- Seluruh pipeline (`klasifikasicnn_imbalanced.py`) sudah siap dijalankan langsung begitu `tensorflow` terpasang.

## 6. Tabel Perbandingan Skenario 1–6
Tabel lengkap tersedia pada `hasil_imbalanced/perbandingan_skenario_1_6.csv` (menggabungkan hasil aktual Skenario 1 & 2 milik Orang A secara *read-only*, serta status `PENDING` untuk Skenario 3–6).

## 7. Analisis Pengaruh Imbalanced Learning & 8. Kontribusi Kelompok
- **ROS** berpotensi meningkatkan *recall* kelas minoritas tanpa membuang data mayoritas, namun berisiko menimbulkan *overfitting* akibat duplikasi sampel dan memperlama waktu training (`3,41×` lebih banyak sampel dibanding `TrainFit`).
- **RUS** mempercepat training secara drastis (`30,2×` lebih sedikit sampel dibanding `TrainFit`), namun berpotensi kehilangan informasi penting dari kelas mayoritas.
- **Catatan Audit Baseline Orang A**: `klasifikasicnn.py` melakukan `MinMaxScaler` sebelum `train_test_split` dan menggunakan PCA (bukan Chi-square) pada Skenario 2.

## 9. Kesimpulan
Pipeline ROS dan RUS bebas *data leakage* telah terverifikasi pada data aktual `covtype.csv`. Evaluasi performa final Skenario 3 vs 4 (berdasarkan Macro F1-score, Balanced Accuracy, dan Recall kelas minoritas) akan dilengkapi setelah training TensorFlow dijalankan.
