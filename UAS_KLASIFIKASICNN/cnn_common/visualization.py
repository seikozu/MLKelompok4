"""Visualisasi akademik bersama (300 DPI) untuk Skenario 1-4."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_confusion_matrix(cm: np.ndarray, kelas_asli: np.ndarray, title: str, out_path: Path, normalize: bool = False):
    nama = [str(k) for k in kelas_asli]
    data = cm.astype("float") / cm.sum(axis=1, keepdims=True) if normalize else cm
    fmt = ".2f" if normalize else "d"
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", xticklabels=nama, yticklabels=nama, ax=ax)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_training_history(history, title: str, out_path: Path):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax[0].plot(history.history["loss"], label="Train Loss", lw=1.8)
    ax[0].plot(history.history["val_loss"], label="Validation Loss", lw=1.8)
    ax[0].set_title("Kurva Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(history.history["accuracy"], label="Train Accuracy", lw=1.8)
    ax[1].plot(history.history["val_accuracy"], label="Validation Accuracy", lw=1.8)
    ax[1].set_title("Kurva Akurasi"); ax[1].set_xlabel("Epoch"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_roc_curve(roc_data: dict, auc_macro: float, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    all_fpr = np.unique(np.concatenate([v[0] for v in roc_data.values()]))
    mean_tpr = np.zeros_like(all_fpr)
    for label, (fpr, tpr, val) in roc_data.items():
        ax.plot(fpr, tpr, lw=1.4, alpha=0.8, label=f"Kelas {label} (AUC = {val:.4f})")
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= len(roc_data)
    ax.plot(all_fpr, mean_tpr, "k--", lw=2.2, label=f"Macro-average (AUC = {auc_macro:.4f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.6)
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=11); ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_chi2_ranking(scores_df: pd.DataFrame, out_path: Path, top_n: int = 25):
    sub = scores_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    colors = ["#55A868" if t else "#4C72B0" for t in sub["terpilih"]]
    ax.barh(sub["fitur"], sub["chi2_score"], color=colors)
    ax.set_xlabel("Chi-square Score")
    ax.set_title(f"Top {top_n} Fitur Berdasarkan Chi-square Score")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
