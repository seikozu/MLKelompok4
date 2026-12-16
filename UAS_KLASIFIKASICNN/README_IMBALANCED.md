# README Orang B — Skenario 3 (ROS) & Skenario 4 (RUS)

Folder kerja Orang B berada di `UAS_KLASIFIKASICNN/` dengan seluruh output disimpan di `UAS_KLASIFIKASICNN/hasil_imbalanced/`.

## Dependency
```powershell
.\.venv\Scripts\python.exe -m pip install -r UAS_KLASIFIKASICNN\requirements_imbalanced.txt
```

## Cara Menjalankan (Terminal Windows)
```powershell
# Smoke test ringan (output ke hasil_imbalanced/smoke_test/)
.\.venv\Scripts\python.exe UAS_KLASIFIKASICNN\klasifikasicnn_imbalanced.py --smoke-test

# Jalankan Skenario 3 saja
.\.venv\Scripts\python.exe UAS_KLASIFIKASICNN\klasifikasicnn_imbalanced.py --scenario 3

# Jalankan Skenario 4 saja
.\.venv\Scripts\python.exe UAS_KLASIFIKASICNN\klasifikasicnn_imbalanced.py --scenario 4

# Jalankan Skenario 3 & 4 (Full Experiment)
.\.venv\Scripts\python.exe UAS_KLASIFIKASICNN\klasifikasicnn_imbalanced.py --scenario both

# Perbarui tabel perbandingan 6 skenario tanpa training ulang
.\.venv\Scripts\python.exe UAS_KLASIFIKASICNN\klasifikasicnn_imbalanced.py --update-comparison
```

## Catatan Environment
`imbalanced-learn 0.14.2` sudah terpasang di `.venv`. Paket `tensorflow` perlu dipasang terlebih dahulu pada environment dengan koneksi stabil sebelum menjalankan `--smoke-test` dan full training.
