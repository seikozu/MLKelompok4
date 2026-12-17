"""Fungsi evaluasi multiclass bersama (Accuracy, Precision, Recall, F1, Balanced Acc, ROC AUC)."""

import time
import numpy as np
import pandas as pd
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
from sklearn.preprocessing import label_binarize
from .config import BATCH_SIZE


def evaluate_multiclass_model(model, X_te_cnn: np.ndarray, y_te: np.ndarray, kelas_asli: np.ndarray, batch_size: int = BATCH_SIZE):
    t0 = time.perf_counter()
    proba = model.predict(X_te_cnn, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(proba, axis=1)
    pred_time = time.perf_counter() - t0

    t_eval = time.perf_counter()
    num_classes = len(kelas_asli)
    nama_kelas = [str(k) for k in kelas_asli]

    acc = accuracy_score(y_te, y_pred)
    bal_acc = balanced_accuracy_score(y_te, y_pred)
    prec_m = precision_score(y_te, y_pred, average="macro", zero_division=0)
    rec_m = recall_score(y_te, y_pred, average="macro", zero_division=0)
    f1_m = f1_score(y_te, y_pred, average="macro", zero_division=0)
    prec_w = precision_score(y_te, y_pred, average="weighted", zero_division=0)
    rec_w = recall_score(y_te, y_pred, average="weighted", zero_division=0)
    f1_w = f1_score(y_te, y_pred, average="weighted", zero_division=0)

    proba_norm = proba / proba.sum(axis=1, keepdims=True)
    auc_m = roc_auc_score(y_te, proba_norm, multi_class="ovr", average="macro", labels=list(range(num_classes)))
    auc_w = roc_auc_score(y_te, proba_norm, multi_class="ovr", average="weighted", labels=list(range(num_classes)))

    y_bin = label_binarize(y_te, classes=list(range(num_classes)))
    roc_data = {}
    auc_rows = []
    for i, label in enumerate(kelas_asli):
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba_norm[:, i])
        val = float(auc(fpr, tpr))
        roc_data[int(label)] = (fpr, tpr, val)
        auc_rows.append({"Kelas_Asli": int(label), "ROC_AUC_OvR": round(val, 4)})
    auc_df = pd.DataFrame(auc_rows)

    cm = confusion_matrix(y_te, y_pred, labels=list(range(num_classes)))
    report_dict = classification_report(y_te, y_pred, target_names=nama_kelas, output_dict=True, zero_division=0)
    eval_time = time.perf_counter() - t_eval

    metrics = {
        "Akurasi": round(float(acc), 4),
        "Balanced_Accuracy": round(float(bal_acc), 4),
        "Presisi_Macro": round(float(prec_m), 4),
        "Recall_Macro": round(float(rec_m), 4),
        "F1_Macro": round(float(f1_m), 4),
        "Presisi_Weighted": round(float(prec_w), 4),
        "Recall_Weighted": round(float(rec_w), 4),
        "F1_Weighted": round(float(f1_w), 4),
        "ROC_AUC_Macro": round(float(auc_m), 4),
        "ROC_AUC_Weighted": round(float(auc_w), 4),
    }
    return metrics, cm, report_dict, roc_data, auc_df, proba_norm, y_pred, pred_time, eval_time
