"""Comprehensive evaluation metrics, statistical significance, and LaTeX table export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, specificity, F1, ROC-AUC, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    try:
        auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": spec,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def paired_bootstrap_significance(
    y_true: np.ndarray,
    prob_proposed: np.ndarray,
    thr_proposed: float,
    prob_baseline: np.ndarray,
    thr_baseline: float,
    segment_ids: np.ndarray | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Block-bootstrap (by segment_id when provided) 95% CIs on F1/AUC difference
    and paired Wilcoxon/t-test p-value between proposed model and a baseline.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    n = len(y_true)
    if segment_ids is None:
        groups = [np.array([i]) for i in range(n)]
    else:
        seg_arr = np.asarray(segment_ids)
        groups = [np.where(seg_arr == s)[0] for s in np.unique(seg_arr)]

    f1_prop_list, f1_base_list, diffs_f1, diffs_auc = [], [], [], []
    num_g = len(groups)

    for _ in range(n_bootstrap):
        chosen = rng.integers(0, num_g, size=num_g)
        idx = np.concatenate([groups[g] for g in chosen])
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        p1 = (prob_proposed[idx] >= thr_proposed).astype(int)
        p2 = (prob_baseline[idx] >= thr_baseline).astype(int)
        f1_1 = f1_score(yt, p1, zero_division=0)
        f1_2 = f1_score(yt, p2, zero_division=0)
        auc_1 = roc_auc_score(yt, prob_proposed[idx])
        auc_2 = roc_auc_score(yt, prob_baseline[idx])
        f1_prop_list.append(f1_1)
        f1_base_list.append(f1_2)
        diffs_f1.append(f1_1 - f1_2)
        diffs_auc.append(auc_1 - auc_2)

    diffs_f1_arr = np.asarray(diffs_f1, dtype=float)
    diffs_auc_arr = np.asarray(diffs_auc, dtype=float)
    if len(diffs_f1_arr) > 5 and np.std(diffs_f1_arr) > 1e-12:
        _, p_ttest = stats.ttest_rel(f1_prop_list, f1_base_list)
        try:
            _, p_wilcoxon = stats.wilcoxon(f1_prop_list, f1_base_list)
        except ValueError:
            p_wilcoxon = 1.0
    else:
        p_ttest, p_wilcoxon = 1.0, 1.0

    return {
        "mean_f1_diff": float(np.mean(diffs_f1_arr)) if len(diffs_f1_arr) else 0.0,
        "f1_diff_ci95_low": float(np.quantile(diffs_f1_arr, 0.025)) if len(diffs_f1_arr) else 0.0,
        "f1_diff_ci95_high": float(np.quantile(diffs_f1_arr, 0.975)) if len(diffs_f1_arr) else 0.0,
        "mean_auc_diff": float(np.mean(diffs_auc_arr)) if len(diffs_auc_arr) else 0.0,
        "auc_diff_ci95_low": float(np.quantile(diffs_auc_arr, 0.025)) if len(diffs_auc_arr) else 0.0,
        "auc_diff_ci95_high": float(np.quantile(diffs_auc_arr, 0.975)) if len(diffs_auc_arr) else 0.0,
        "paired_t_pvalue": float(p_ttest),
        "wilcoxon_pvalue": float(p_wilcoxon),
        "n_valid_bootstraps": int(len(diffs_f1_arr)),
    }


def save_latex_table(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    """Export a DataFrame as a clean booktabs LaTeX table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    latex_body = df.to_latex(index=False, escape=True)
    content = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        f"{latex_body}"
        "}\n"
        "\\end{table}\n"
    )
    path.write_text(content, encoding="utf-8")
