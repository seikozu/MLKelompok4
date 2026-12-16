# Laporan Pengujian & Quality Assurance — Orang B

| Item Pengujian | Status | Keterangan Aktual |
|---|---|---|
| Dataset `covtype.csv` dapat dibaca | **PASS** | `581.012` baris × `55` kolom (`0` missing values) |
| Syntax & struktur `klasifikasicnn_imbalanced.py` | **PASS** | `python -m py_compile` berhasil tanpa error |
| Pemisahan fitur & target (`Cover_Type`) | **PASS** | 54 fitur, 7 kelas (`1..7` → `0..6`) |
| Split 80:20 + Validation 10% tanpa overlap indeks | **PASS** | `TrainFit=418.328`, `Val=46.481`, `Test=116.203` (`isdisjoint == True`) |
| `MinMaxScaler` hanya di-fit pada `TrainFit` | **PASS** | Mencegah data leakage |
| `RandomOverSampler(sampling_strategy="auto")` | **PASS** | `1.427.832` sampel (`203.976` per kelas, `0.99` detik) |
| `RandomUnderSampler(sampling_strategy="auto")` | **PASS** | `13.846` sampel (`1.978` per kelas, `0.12` detik) |
| Analisis & plot distribusi kelas | **PASS** | `distribusi_kelas_*.csv` & `perbandingan_distribusi_kelas.png` (300 DPI) |
| Smoke test & Full training 1D CNN (Skenario 3 & 4) | **NOT RUN** | Terblokir instalasi `tensorflow` (unduhan wheel `374.8 MB` macet/timeout di jaringan) |
| Integritas file Orang A (`klasifikasicnn.py`, `hasil_uas/`) | **PASS** | Tidak ada file Orang A yang diubah atau ditimpa |
