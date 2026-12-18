# -*- coding: utf-8 -*-
"""
UAS PRAKTIKUM MACHINE LEARNING - ORANG C
Skenario 5 : Chi-square + Random Oversampling (ROS) + 1D CNN
Skenario 6 : Chi-square + Random Undersampling (RUS) + 1D CNN

Alur (bebas data leakage):
  split 80:20 (stratified) -> val 10% dari train -> MinMaxScaler (fit di TrainFit)
  -> Chi-square SelectKBest (fit di TrainFit) -> ROS / RUS (HANYA TrainFit)
  -> 1D CNN -> evaluasi pada Test (tidak pernah di-resampling).

File ini memakai ulang fungsi dari klasifikasicnn_imbalanced.py (Orang B),
jadi letakkan di folder yang sama dengan file tersebut.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2

import klasifikasicnn_imbalanced as B  # fungsi bersama (split, scaler, CNN, evaluasi, plot)

OUTPUT_DIR = B.PROJECT_DIR / "hasil_chisquare_imbalanced"
DEFAULT_K = 30  # samakan dengan CHI2_K milik Orang A (cnn_common/config.py)


def load_data(path, sample_frac=None):
    """Loader sendiri: groupby().apply() di pandas baru membuang kolom target."""
    df = pd.read_csv(path)
    if sample_frac:
        df = (df.groupby(B.TARGET_COL, group_keys=False)
                .sample(frac=sample_frac, random_state=B.RANDOM_STATE)
                .reset_index(drop=True))
    return df


def resolve_k(cli_k):
    if cli_k:
        return cli_k
    try:
        from cnn_common.config import CHI2_K  # nilai k milik Orang A
        return int(CHI2_K)
    except Exception:
        return DEFAULT_K


def fit_chisquare(X_tr, y_tr, X_va, X_te, feat_names, k, out_dir):
    """Chi-square di-fit HANYA pada TrainFit (data sudah MinMax 0-1, jadi non-negatif)."""
    t0 = time.perf_counter()
    selector = SelectKBest(score_func=chi2, k=k).fit(X_tr, y_tr)
    fs_time = time.perf_counter() - t0
    mask = selector.get_support()
    selected = [f for f, m in zip(feat_names, mask) if m]

    scores = pd.DataFrame({"Fitur": feat_names, "Chi2_Score": selector.scores_, "p_value": selector.pvalues_,
                           "Terpilih": mask}).sort_values("Chi2_Score", ascending=False)
    scores.to_csv(out_dir / "chi_square_ranking.csv", index=False)
    top = scores.head(k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.28 * k + 1.5))
    ax.barh(top["Fitur"], top["Chi2_Score"], color="#4C72B0")
    ax.set_title(f"Top-{k} Fitur Chi-square (fit di TrainFit)")
    ax.set_xlabel("Skor Chi-square")
    fig.tight_layout(); fig.savefig(out_dir / "chi_square_ranking.png", dpi=300); plt.close(fig)

    return selector.transform(X_tr), selector.transform(X_va), selector.transform(X_te), selected, fs_time


def run_one(num, name, method, X_res, y_res, ctx, k, selected, fs_time, res_time):
    res = B._run_single_scenario(
        scenario_num=num, scenario_name=name, resampling_method=method,
        X_train_res=X_res, y_train_res=y_res, X_val_cnn=ctx["X_val_cnn"], y_val=ctx["y_val"],
        X_test_cnn=ctx["X_test_cnn"], y_test=ctx["y_test"], kelas_asli=ctx["kelas_asli"],
        resample_time=res_time, prep_time=ctx["prep_time"] + fs_time,
        output_dir=ctx["output_dir"], epochs=ctx["epochs"], batch_size=ctx["batch_size"],
    )
    res["Feature_Selection"] = f"Chi-square ({k} fitur)"
    res["Waktu_FeatureSelection_detik"] = round(fs_time, 4)
    # bundle untuk Streamlit
    bundle = ctx["output_dir"] / f"skenario_{num}_bundle"
    bundle.mkdir(exist_ok=True)
    (bundle / "info.json").write_text(json.dumps({
        "skenario": name, "fitur_terpilih": selected, "semua_fitur": ctx["feat_names"],
        "kelas": [int(c) for c in ctx["kelas_asli"]], "metrik": {m: res[m] for m in
        ["Akurasi", "Balanced Accuracy", "F1-score (macro)", "AUC (OvR macro)"]}}, indent=2), encoding="utf-8")
    joblib.dump(ctx["scaler"], bundle / "scaler.joblib")
    import shutil
    shutil.copy(ctx["output_dir"] / f"model_skenario_{num}.keras", bundle / "model.keras")
    return res


def main():
    ap = argparse.ArgumentParser(description="Orang C: Skenario 5 (Chi2+ROS) & 6 (Chi2+RUS)")
    ap.add_argument("--scenario", choices=["5", "6", "both"], default="both")
    ap.add_argument("--k", type=int, default=None, help="jumlah fitur Chi-square")
    ap.add_argument("--data", type=str, default=None, help="path covtype.csv / covtype.txt")
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()

    out = OUTPUT_DIR / "smoke_test" if a.smoke_test else OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    k = resolve_k(a.k)
    epochs = 2 if a.smoke_test else B.EPOCHS
    bs = 256 if a.smoke_test else B.BATCH_SIZE
    B.set_random_seed(B.RANDOM_STATE)
    B.save_environment_info(out)

    t0 = time.perf_counter()
    df = load_data(Path(a.data) if a.data else B.DATA_PATH, 0.02 if a.smoke_test else None)
    df, missing = B.check_missing_values(df)
    X, y, kelas_asli = B.prepare_data(df)
    feat_names = list(X.columns)
    X_trf, X_val, X_test, y_trf, y_val, y_test = B.split_dataset(X, y)
    X_tr, X_va, X_te, scaler = B.scale_features(X_trf, X_val, X_test)
    prep_time = time.perf_counter() - t0

    y_tr, y_va, y_te = (np.asarray(v, dtype="int32") for v in (y_trf, y_val, y_test))
    X_tr_c, X_va_c, X_te_c, selected, fs_time = fit_chisquare(X_tr, y_tr, X_va, X_te, feat_names, k, out)
    print(f"Chi-square: {X_tr.shape[1]} -> {k} fitur ({fs_time:.3f}s)")

    # Resampling SETELAH feature selection, hanya pada TrainFit
    X_ros, y_ros, t_ros = B.apply_random_oversampling(X_tr_c, y_tr)
    X_rus, y_rus, t_rus = B.apply_random_undersampling(X_tr_c, y_tr)
    d0, d5, d6 = B.analyze_class_distribution(y_tr, y_ros, y_rus, kelas_asli, out)
    B.plot_class_distribution(d0, d5, d6, out / "perbandingan_distribusi_kelas.png")

    ctx = dict(X_val_cnn=B.reshape_cnn_input(X_va_c), y_val=y_va, X_test_cnn=B.reshape_cnn_input(X_te_c),
               y_test=y_te, kelas_asli=kelas_asli, prep_time=prep_time, output_dir=out, epochs=epochs,
               batch_size=bs, scaler=scaler, feat_names=feat_names)
    (out / "konfigurasi_eksperimen.json").write_text(json.dumps({
        "chi2_k": k, "fitur_terpilih": selected, "epochs": epochs, "batch_size": bs,
        "random_state": B.RANDOM_STATE, "train_fit": len(y_tr), "val": len(y_va), "test": len(y_te)}, indent=2))

    results = []
    if a.scenario in ("5", "both"):
        results.append(run_one(5, f"Skenario 5 : Chi-square ({k} fitur) + ROS + 1D CNN", "RandomOverSampler (auto)",
                               X_ros, y_ros, ctx, k, selected, fs_time, t_ros))
    if a.scenario in ("6", "both"):
        results.append(run_one(6, f"Skenario 6 : Chi-square ({k} fitur) + RUS + 1D CNN", "RandomUnderSampler (auto)",
                               X_rus, y_rus, ctx, k, selected, fs_time, t_rus))
    pd.DataFrame(results).to_csv(out / "rekap_hasil_chisquare_imbalanced.csv", index=False)
    (out / "rekap_hasil_chisquare_imbalanced.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("Selesai. Output:", out)


if __name__ == "__main__":
    main()