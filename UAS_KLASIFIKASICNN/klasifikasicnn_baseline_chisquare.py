# -*- coding: utf-8 -*-
"""
UAS PRAKTIKUM MACHINE LEARNING - ORANG A
Fondasi Bersama, Skenario 1 (Baseline) & Skenario 2 (Chi-square) pada covtype.csv.
- Menggunakan cnn_common/ agar bebas data leakage (MinMaxScaler & Chi-square fit HANYA pada TrainFit).
- Menyimpan artefak bersama ke hasil_bersama/ dan hasil Orang A ke hasil_baseline_chisquare/.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cnn_common.config import (
    BATCH_SIZE,
    CHI2_K,
    DATA_PATH,
    EPOCHS,
    HASIL_A_DIR,
    HASIL_BERSAMA_DIR,
    LEARNING_RATE,
    RANDOM_STATE,
    save_shared_config,
    set_all_seeds,
)
from cnn_common.evaluation import evaluate_multiclass_model
from cnn_common.feature_selection import fit_apply_chisquare
from cnn_common.model import build_cnn_model, reshape_cnn_input, train_cnn_model
from cnn_common.preprocessing import load_and_check_data, prepare_split_and_scale
from cnn_common.visualization import (
    plot_chi2_ranking,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_history,
)


def _save_scenario_outputs(
    out_dir: Path,
    scenario_name: str,
    model,
    history,
    metrics: dict,
    cm: np.ndarray,
    report_dict: dict,
    roc_data: dict,
    auc_df: pd.DataFrame,
    proba: np.ndarray,
    y_pred: np.ndarray,
    kelas_asli: np.ndarray,
    timing: dict,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.keras")
    with open(out_dir / "model_summary.txt", "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n"))

    hist_df = pd.DataFrame(history.history)
    hist_df.insert(0, "epoch", range(1, len(hist_df) + 1))
    hist_df.to_csv(out_dir / "training_history.csv", index=False)
    (out_dir / "training_history.json").write_text(json.dumps(history.history, indent=2), encoding="utf-8")

    plot_training_history(history, scenario_name, out_dir / "kurva_training.png")
    plot_confusion_matrix(cm, kelas_asli, f"Confusion Matrix - {scenario_name}", out_dir / "confusion_matrix.png", False)
    plot_confusion_matrix(
        cm, kelas_asli, f"Normalized Confusion Matrix - {scenario_name}", out_dir / "confusion_matrix_normalized.png", True
    )
    plot_roc_curve(roc_data, metrics["ROC_AUC_Macro"], f"ROC Curve - {scenario_name}", out_dir / "roc_curve.png")

    pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "Kelas"}).to_csv(
        out_dir / "classification_report.csv", index=False
    )
    (out_dir / "classification_report.json").write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
    auc_df.to_csv(out_dir / "auc_per_kelas.csv", index=False)
    (out_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(out_dir / "evaluation_metrics.csv", index=False)
    (out_dir / "waktu_komputasi.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "predictions.npz", y_pred=y_pred, proba=proba)


def _run_scenario(
    scenario_num: int,
    scenario_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    kelas_asli: np.ndarray,
    out_dir: Path,
    prep_time: float,
    fs_time: float,
    epochs: int,
    batch_size: int,
) -> dict:
    import tensorflow as tf

    set_all_seeds(RANDOM_STATE)
    tf.keras.backend.clear_session()

    X_tr_cnn = reshape_cnn_input(X_tr)
    X_va_cnn = reshape_cnn_input(X_va)
    X_te_cnn = reshape_cnn_input(X_te)

    model = build_cnn_model(X_tr_cnn.shape[1], len(kelas_asli), learning_rate=LEARNING_RATE)
    history, train_time = train_cnn_model(model, X_tr_cnn, y_tr, X_va_cnn, y_va, epochs=epochs, batch_size=batch_size)
    metrics, cm, report_dict, roc_data, auc_df, proba, y_pred, pred_time, eval_time = evaluate_multiclass_model(
        model, X_te_cnn, y_te, kelas_asli, batch_size=batch_size
    )

    timing = {
        "Waktu_Preprocessing_detik": round(prep_time, 4),
        "Waktu_Feature_Selection_detik": round(fs_time, 4),
        "Waktu_Training_detik": round(train_time, 4),
        "Waktu_Testing_detik": round(pred_time, 4),
        "Waktu_Evaluasi_detik": round(eval_time, 4),
        "Total_Waktu_detik": round(prep_time + fs_time + train_time + pred_time + eval_time, 4),
        "Epoch_Aktual": len(history.history["loss"]),
        "Jumlah_Parameter": int(model.count_params()),
    }
    _save_scenario_outputs(
        out_dir, scenario_name, model, history, metrics, cm, report_dict, roc_data, auc_df, proba, y_pred, kelas_asli, timing
    )
    del model
    tf.keras.backend.clear_session()
    gc.collect()

    return {
        "Nomor_Skenario": scenario_num,
        "Skenario": scenario_name,
        "Jumlah_Fitur": int(X_tr.shape[1]),
        "Jumlah_Data_Training": int(len(y_tr)),
        **metrics,
        "Waktu_Training_detik": round(train_time, 2),
        "Waktu_Testing_detik": round(pred_time, 2),
        "Status_Eksperimen": "COMPLETED",
    }


def main():
    parser = argparse.ArgumentParser(description="Orang A: Baseline & Chi-square 1D CNN")
    parser.add_argument("--scenario", choices=["1", "2", "both"], default="both")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--prep-only", action="store_true", help="Jalankan preprocessing, split, dan Chi-square saja")
    args = parser.parse_args()

    set_all_seeds(RANDOM_STATE)
    base_out = HASIL_A_DIR / "smoke_test" if args.smoke_test else HASIL_A_DIR
    shared_out = HASIL_BERSAMA_DIR / "smoke_test" if args.smoke_test else HASIL_BERSAMA_DIR
    base_out.mkdir(parents=True, exist_ok=True)
    shared_out.mkdir(parents=True, exist_ok=True)
    save_shared_config(shared_out)

    t0 = time.perf_counter()
    df, missing_df = load_and_check_data(DATA_PATH, sample_frac=0.02 if args.smoke_test else None)
    missing_df.to_csv(shared_out / "laporan_missing_value.csv", index=False)
    X_tr, X_va, X_te, y_tr, y_va, y_te, kelas_asli, feat_names, _ = prepare_split_and_scale(df, shared_dir=shared_out)
    prep_time = time.perf_counter() - t0

    analisis_dir = base_out / "analisis_fitur"
    X_tr_c2, X_va_c2, X_te_c2, _, scores_df, fs_time = fit_apply_chisquare(
        X_tr, y_tr, X_va, X_te, feat_names, k=CHI2_K, analisis_dir=analisis_dir, shared_dir=shared_out
    )
    plot_chi2_ranking(scores_df, analisis_dir / "chi_square_ranking.png", top_n=CHI2_K)

    if args.prep_only:
        print(f"Preprocessing & Chi-square selesai. Fitur awal={X_tr.shape[1]}, terpilih={X_tr_c2.shape[1]}, waktu={fs_time:.4f}s")
        return

    epochs = 2 if args.smoke_test else EPOCHS
    batch_size = 256 if args.smoke_test else BATCH_SIZE
    results = []
    if args.scenario in ("1", "both"):
        results.append(
            _run_scenario(
                1, "Skenario 1 : Baseline (MinMaxScaler + 1D CNN)",
                X_tr, y_tr, X_va, y_va, X_te, y_te, kelas_asli,
                base_out / "skenario_1_baseline", prep_time, 0.0, epochs, batch_size,
            )
        )
    if args.scenario in ("2", "both"):
        results.append(
            _run_scenario(
                2, f"Skenario 2 : Chi-square ({CHI2_K} fitur) + 1D CNN",
                X_tr_c2, y_tr, X_va_c2, y_va, X_te_c2, y_te, kelas_asli,
                base_out / "skenario_2_chisquare", prep_time, fs_time, epochs, batch_size,
            )
        )

    pd.DataFrame(results).to_csv(base_out / "rekap_hasil_baseline_chisquare.csv", index=False)
    (base_out / "rekap_hasil_baseline_chisquare.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
