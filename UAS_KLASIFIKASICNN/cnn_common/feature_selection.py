"""Seleksi fitur Chi-square (SelectKBest + chi2) bebas data leakage."""

import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2

from .config import CHI2_K, HASIL_BERSAMA_DIR


def fit_apply_chisquare(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    feature_names: list[str],
    k: int = CHI2_K,
    analisis_dir: Path | None = None,
    shared_dir: Path = HASIL_BERSAMA_DIR,
):
    t0 = time.perf_counter()
    selector = SelectKBest(score_func=chi2, k=k)
    X_tr_sel = selector.fit_transform(X_tr, y_tr).astype("float32")
    X_va_sel = selector.transform(X_va).astype("float32")
    X_te_sel = selector.transform(X_te).astype("float32")
    elapsed = time.perf_counter() - t0

    support = selector.get_support()
    scores_df = pd.DataFrame({
        "fitur": feature_names,
        "chi2_score": selector.scores_,
        "p_value": selector.pvalues_,
        "terpilih": support,
    }).sort_values("chi2_score", ascending=False).reset_index(drop=True)

    shared_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(selector, shared_dir / "chi_square_selector.joblib")

    if analisis_dir is not None:
        analisis_dir.mkdir(parents=True, exist_ok=True)
        scores_df.to_csv(analisis_dir / "chi_square_feature_scores.csv", index=False)
        scores_df[scores_df["terpilih"]].to_csv(analisis_dir / "selected_features.csv", index=False)
        scores_df[~scores_df["terpilih"]].to_csv(analisis_dir / "unselected_features.csv", index=False)
        summary = {
            "k": int(k),
            "jumlah_fitur_awal": len(feature_names),
            "jumlah_fitur_akhir": int(k),
            "persen_dieliminasi": round((1 - k / len(feature_names)) * 100.0, 2),
            "waktu_seleksi_detik": round(elapsed, 4),
        }
        (analisis_dir / "feature_selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return X_tr_sel, X_va_sel, X_te_sel, selector, scores_df, elapsed
