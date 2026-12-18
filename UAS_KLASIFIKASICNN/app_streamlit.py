# -*- coding: utf-8 -*-
"""
UI Streamlit - Prediksi Forest Cover Type (1D CNN, Skenario 1-6)
Jalankan dari folder proyek:  streamlit run app_streamlit.py

Membaca langsung dari folder hasil yang sudah ada (tanpa langkah export):
  Skenario 1,2 : hasil_baseline_chisquare/skenario_{1_baseline,2_chisquare}/model.keras
                 (scaler & daftar fitur Chi-square dicari di hasil_bersama/)
  Skenario 3,4 : hasil_imbalanced/model_skenario_{3,4}.keras + minmax_scaler_orang_b.joblib
  Skenario 5,6 : hasil_chisquare_imbalanced/model_skenario_{5,6}.keras
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Forest Cover Type Predictor", page_icon="🌲", layout="wide")

ROOT = Path(__file__).resolve().parent
A_DIR, SHARED_DIR = ROOT / "hasil_baseline_chisquare", ROOT / "hasil_bersama"
B_DIR, C_DIR = ROOT / "hasil_imbalanced", ROOT / "hasil_chisquare_imbalanced"
TARGET = "Cover_Type"
KELAS = [1, 2, 3, 4, 5, 6, 7]
NAMA_KELAS = {1: "Spruce/Fir", 2: "Lodgepole Pine", 3: "Ponderosa Pine", 4: "Cottonwood/Willow",
              5: "Aspen", 6: "Douglas-fir", 7: "Krummholz"}
NUM_COLS = {
    "Elevation": (1800, 4000, 2950), "Aspect": (0, 360, 150), "Slope": (0, 70, 14),
    "Horizontal_Distance_To_Hydrology": (0, 1500, 270), "Vertical_Distance_To_Hydrology": (-200, 700, 45),
    "Horizontal_Distance_To_Roadways": (0, 7500, 2000), "Hillshade_9am": (0, 255, 212),
    "Hillshade_Noon": (0, 255, 223), "Hillshade_3pm": (0, 255, 142),
    "Horizontal_Distance_To_Fire_Points": (0, 7500, 1980),
}
METRIK = ["Akurasi", "Balanced Accuracy", "F1-score (macro)", "AUC (OvR macro)"]


# ------------------------------------------------------------------ penemuan file
def _json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def norm_metrics(m: dict) -> dict:
    out = dict.fromkeys(METRIK)
    for k, v in (m or {}).items():
        kl = k.lower()
        if not isinstance(v, (int, float)):
            continue
        if "balanced" in kl:
            out["Balanced Accuracy"] = v
        elif ("akurasi" in kl or "accuracy" in kl) and out["Akurasi"] is None:
            out["Akurasi"] = v
        elif "f1" in kl and "macro" in kl:
            out["F1-score (macro)"] = v
        elif "auc" in kl and "macro" in kl:
            out["AUC (OvR macro)"] = v
    return out


def _rekap(path: Path, num: int) -> dict:
    data = _json(path)
    if isinstance(data, list):
        for r in data:
            if r.get("Nomor_Skenario") == num:
                return r
    return {}


def _valid(p: Path) -> bool:
    return p.is_file() and "smoke_test" not in p.parts and "arsip_legacy" not in p.parts


def find_minmax(dirs, name_hint=None):
    for d in dirs:
        if not d.exists():
            continue
        for f in sorted(d.rglob("*.joblib")):
            if not _valid(f):
                continue
            try:
                if joblib.load(f).__class__.__name__ == "MinMaxScaler":
                    return f
            except Exception:
                pass
    return None


def discover():
    """Daftar skenario yang modelnya ditemukan. Scaler/fitur diselesaikan saat model dimuat."""
    specs = []
    ada = lambda p: _valid(p)
    # 1 & 2 (Orang A)
    for num, sub, nama in ((1, "skenario_1_baseline", "Skenario 1 : Baseline (1D CNN)"),
                           (2, "skenario_2_chisquare", "Skenario 2 : Chi-square + 1D CNN")):
        mp = A_DIR / sub / "model.keras"
        if ada(mp):
            mj = _json(A_DIR / sub / "evaluation_metrics.json") or {}
            specs.append(dict(num=num, nama=nama, model=mp, scaler_dirs=[SHARED_DIR, A_DIR],
                              chi=(num == 2), metrik=norm_metrics(mj)))
    # 3 & 4 (Orang B)
    for num, nama in ((3, "Skenario 3 : ROS + 1D CNN"), (4, "Skenario 4 : RUS + 1D CNN")):
        mp = B_DIR / f"model_skenario_{num}.keras"
        if ada(mp):
            specs.append(dict(num=num, nama=nama, model=mp, scaler_file=B_DIR / "minmax_scaler_orang_b.joblib",
                              scaler_dirs=[B_DIR, SHARED_DIR], chi=False,
                              metrik=norm_metrics(_rekap(B_DIR / "rekap_hasil_imbalanced.json", num))))
    # 5 & 6 (Chi-square + resampling)
    for num, nama in ((5, "Skenario 5 : Chi-square + ROS + 1D CNN"), (6, "Skenario 6 : Chi-square + RUS + 1D CNN")):
        mp = C_DIR / f"model_skenario_{num}.keras"
        if not ada(mp):
            mp = C_DIR / f"skenario_{num}_bundle" / "model.keras"
        if not ada(mp):
            mp = ROOT / "bundles" / f"skenario_{num}" / "model.keras"
        if ada(mp):
            cands = [C_DIR / f"skenario_{num}_bundle" / "scaler.joblib", ROOT / "bundles" / f"skenario_{num}" / "scaler.joblib"]
            specs.append(dict(num=num, nama=nama, model=mp, scaler_file=next((c for c in cands if c.exists()), None),
                              scaler_dirs=[C_DIR, B_DIR, SHARED_DIR], chi=True,
                              metrik=norm_metrics(_rekap(C_DIR / "rekap_hasil_chisquare_imbalanced.json", num))))
    return sorted(specs, key=lambda s: s["num"])


def feature_names_from_data():
    for n in ("covtype.csv", "covtype.txt"):
        if (ROOT / n).exists():
            return [c for c in pd.read_csv(ROOT / n, nrows=1).columns if c != TARGET]
    return None


def find_selected(feat_all, k, num):
    """Cari daftar k fitur Chi-square dari file yang sudah ada (json/csv/joblib)."""
    files = []
    for d in (C_DIR, SHARED_DIR, A_DIR) if num >= 5 else (SHARED_DIR, A_DIR):
        if d.exists():
            files += [f for f in d.rglob("*") if _valid(f) and f.suffix in (".json", ".csv", ".joblib")
                      and any(t in f.name.lower() for t in ("chi", "select", "terpilih", "rank", "konfig", "config"))]
    for f in sorted(files):
        try:
            cand = None
            if f.suffix == ".json":
                j = _json(f)
                vals = [j] if isinstance(j, list) else [v for v in (j or {}).values() if isinstance(v, list)]
                for v in vals:
                    if v and all(isinstance(x, str) for x in v) and set(v) <= set(feat_all) and len(v) == k:
                        cand = v
            elif f.suffix == ".csv":
                df = pd.read_csv(f)
                fc = next((c for c in df.columns if df[c].astype(str).isin(feat_all).mean() > 0.9), None)
                if fc is None:
                    continue
                bc = next((c for c in df.columns if any(t in c.lower() for t in ("terpilih", "selected", "support"))), None)
                sc = next((c for c in df.columns if df[c].dtype.kind == "f" and ("score" in c.lower() or "chi" in c.lower())), None)
                if bc is not None:
                    cand = df.loc[df[bc].astype(str).str.lower().isin(["true", "1", "ya", "yes"]), fc].tolist()
                elif sc is not None:
                    cand = df.sort_values(sc, ascending=False)[fc].head(k).tolist()
            else:
                sel = joblib.load(f)
                if hasattr(sel, "get_support"):
                    cand = [c for c, m in zip(feat_all, sel.get_support()) if m]
            if cand and len(cand) == k:
                return [c for c in feat_all if c in set(cand)]
        except Exception:
            continue
    return None


@st.cache_resource(show_spinner="Memuat model...")
def load_spec(num: int):
    import tensorflow as tf
    spec = next(s for s in discover() if s["num"] == num)
    model = tf.keras.models.load_model(spec["model"])
    k = int(model.input_shape[1])

    sf = spec.get("scaler_file")
    sf = sf if sf and Path(sf).exists() else find_minmax(spec["scaler_dirs"])
    if sf is None:
        raise FileNotFoundError("File MinMaxScaler (.joblib) tidak ditemukan di folder hasil.")
    scaler = joblib.load(sf)
    fn = getattr(scaler, "feature_names_in_", None)
    feat_all = list(fn) if fn is not None else (feature_names_from_data() or [])
    if not feat_all:
        raise FileNotFoundError("Nama fitur tidak diketahui (covtype.csv tidak ada di folder proyek).")

    if k == len(feat_all):
        selected = feat_all
    else:
        selected = find_selected(feat_all, k, num)
        if selected is None:
            raise FileNotFoundError(f"Model memakai {k} fitur, tetapi daftar fitur Chi-square-nya tidak ditemukan.")
    return model, scaler, feat_all, selected


def predict(num, df_raw: pd.DataFrame):
    model, scaler, feat_all, selected = load_spec(num)
    df = df_raw.reindex(columns=feat_all).astype("float64")
    if df.isna().any().any():
        raise ValueError("Ada kolom fitur yang hilang / bernilai kosong pada data input.")
    arr = scaler.transform(df if hasattr(scaler, "feature_names_in_") else df.to_numpy())
    idx = [feat_all.index(f) for f in selected]
    X = np.asarray(arr)[:, idx].astype("float32").reshape(-1, len(idx), 1)
    p = model.predict(X, verbose=0)
    return p / p.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ UI
st.title("🌲 Prediksi Forest Cover Type")
specs = discover()
if not specs:
    st.error("Tidak ada model ditemukan. Pastikan app_streamlit.py satu folder dengan folder hasil_* "
             "(hasil_baseline_chisquare, hasil_imbalanced, hasil_chisquare_imbalanced).")
    st.stop()


def _f1(s):
    v = s["metrik"].get("F1-score (macro)")
    return -1 if v is None else v


best = int(np.argmax([_f1(s) for s in specs]))
with st.sidebar:
    st.header("Model")
    i = st.selectbox("Pilih model", range(len(specs)), index=best,
                     format_func=lambda j: specs[j]["nama"] + (" ⭐ terbaik" if j == best and _f1(specs[j]) >= 0 else ""))
    spec = specs[i]
    for nama in METRIK:
        v = spec["metrik"].get(nama)
        st.metric(nama, "-" if v is None else f"{v:.4f}")
    if _f1(spec) < 0:
        st.caption("Metrik tidak ditemukan di file hasil; model terbaik tidak bisa ditentukan otomatis.")
    try:
        load_spec(spec["num"])
        st.success("Model siap dipakai")
        ready = True
    except Exception as e:
        st.error(f"Model tidak bisa dimuat: {e}")
        ready = False

tab1, tab2, tab3 = st.tabs(["Prediksi Manual", "Prediksi CSV", "Perbandingan Model"])

with tab1:
    c1, c2 = st.columns(2)
    row = {}
    with c1:
        for n, (lo, hi, d) in NUM_COLS.items():
            row[n] = st.number_input(n, float(lo), float(hi), float(d))
    with c2:
        wa = st.selectbox("Wilderness Area", [1, 2, 3, 4], format_func=lambda j: f"Wilderness_Area{j}")
        so = st.selectbox("Soil Type", list(range(1, 41)), index=9, format_func=lambda j: f"Soil_Type{j}")
        st.caption("Fitur biner (one-hot) dibentuk otomatis dari pilihan di atas.")
    for j in range(1, 5):
        row[f"Wilderness_Area{j}"] = int(j == wa)
    for j in range(1, 41):
        row[f"Soil_Type{j}"] = int(j == so)

    if st.button("Prediksi", type="primary", disabled=not ready):
        p = predict(spec["num"], pd.DataFrame([row]))[0]
        k = int(np.argmax(p))
        st.success(f"Prediksi: **Kelas {KELAS[k]} – {NAMA_KELAS[KELAS[k]]}** (keyakinan {p[k]:.1%})")
        st.bar_chart(pd.DataFrame({"Probabilitas": p}, index=[f"{c} – {NAMA_KELAS[c]}" for c in KELAS]))

with tab2:
    st.write("Unggah CSV dengan kolom fitur seperti dataset covtype (kolom `Cover_Type` opsional).")
    up = st.file_uploader("File CSV", type=["csv", "txt"])
    if up and ready:
        df = pd.read_csv(up)
        try:
            P = predict(spec["num"], df)
        except Exception as e:
            st.error(str(e))
        else:
            out = df.copy()
            out["Prediksi"] = [KELAS[j] for j in P.argmax(1)]
            out["Nama_Prediksi"] = out["Prediksi"].map(NAMA_KELAS)
            out["Keyakinan"] = P.max(1).round(4)
            st.dataframe(out.head(200))
            if TARGET in df.columns:
                st.metric("Akurasi pada file ini", f"{(out['Prediksi'] == df[TARGET]).mean():.4f}")
            st.download_button("Unduh hasil", out.to_csv(index=False).encode(), "hasil_prediksi.csv")

with tab3:
    tabel = pd.DataFrame([{"Skenario": s["nama"], **s["metrik"]} for s in specs])
    st.dataframe(tabel, use_container_width=True)
    if tabel[METRIK[:3]].notna().any().any():
        st.bar_chart(tabel.set_index("Skenario")[["Akurasi", "Balanced Accuracy", "F1-score (macro)"]])
    st.caption("Model terbaik dipilih otomatis berdasarkan F1-score (macro).")