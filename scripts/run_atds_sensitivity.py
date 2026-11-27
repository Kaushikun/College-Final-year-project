"""Stage 4 CLI: ATDS Parameter Sensitivity Analysis (alpha, threshold, sustained_seconds, cooldown_seconds)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.atds import apply_atds_to_stream
from src.utils import load_config, resolve_path, save_json


def _evaluate_atds_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    segment_ids: np.ndarray,
    timestamps: np.ndarray,
    alpha: float,
    threshold: float,
    sustained_seconds: float,
    cooldown_seconds: float,
) -> dict[str, float]:
    out = apply_atds_to_stream(
        probs=probs,
        segment_ids=segment_ids,
        timestamps=timestamps,
        alpha=alpha,
        threshold=threshold,
        sustained_seconds=sustained_seconds,
        cooldown_seconds=cooldown_seconds,
    )
    preds = out["sustained_preds"]
    alerts = out["alert_triggers"]
    f1 = float(f1_score(y_true, preds, zero_division=0))

    alert_mask = y_true == 0
    fp_windows = int(np.sum((preds == 1) & alert_mask))
    far = float(fp_windows / max(int(np.sum(alert_mask)), 1))

    false_alert_events = int(np.sum((alerts == 1) & alert_mask))
    total_alerts = int(np.sum(alerts == 1))

    # Mean detection delay across true drowsy segments that trigger detection
    delays = []
    for seg_id in np.unique(segment_ids):
        idx = np.where(segment_ids == seg_id)[0]
        if y_true[idx[0]] != 1:
            continue
        t_start = timestamps[idx[0]]
        hits = np.where(preds[idx] == 1)[0]
        if len(hits) > 0:
            delays.append(float(timestamps[idx[hits[0]]] - t_start))
    mean_delay = float(np.mean(delays)) if delays else float("nan")

    return {
        "alpha": alpha,
        "threshold": threshold,
        "sustained_seconds": sustained_seconds,
        "cooldown_seconds": cooldown_seconds,
        "f1": f1,
        "false_alarm_rate": far,
        "mean_detection_delay_sec": mean_delay,
        "total_alerts": total_alerts,
        "false_alert_events": false_alert_events,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: ATDS sensitivity analysis & plots.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    preds_dir = results_dir / "predictions"
    metrics_dir = results_dir / "metrics"
    plots_dir = results_dir / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(preds_dir / "primary_test_predictions.npz")
    y_test = npz["y_test"]
    probs = npz["prob__GRU+XGBoost (Proposed)"]
    meta = pd.read_csv(preds_dir / "test_window_metadata.csv")
    segment_ids = meta["segment_id"].to_numpy()
    nominal_fps = float(cfg["data_prep"]["nominal_fps"])
    timestamps = meta["end_frame"].to_numpy(dtype=float) / nominal_fps

    atds_cfg = cfg["atds"]
    base_alpha = float(atds_cfg["alpha"])
    base_thr = float(atds_cfg["threshold"])
    base_sust = float(atds_cfg["sustained_seconds"])
    base_cool = float(atds_cfg["cooldown_seconds"])
    sweep = atds_cfg["sweep"]

    # 1. 1D sensitivity sweeps
    sweep_rows = []
    for a in sweep["alphas"]:
        r = _evaluate_atds_metrics(probs, y_test, segment_ids, timestamps, float(a), base_thr, base_sust, base_cool)
        r["swept_param"] = "alpha"
        sweep_rows.append(r)
    for th in sweep["thresholds"]:
        r = _evaluate_atds_metrics(probs, y_test, segment_ids, timestamps, base_alpha, float(th), base_sust, base_cool)
        r["swept_param"] = "threshold"
        sweep_rows.append(r)
    for su in sweep["sustained_seconds"]:
        r = _evaluate_atds_metrics(probs, y_test, segment_ids, timestamps, base_alpha, base_thr, float(su), base_cool)
        r["swept_param"] = "sustained_seconds"
        sweep_rows.append(r)
    for co in sweep["cooldown_seconds"]:
        r = _evaluate_atds_metrics(probs, y_test, segment_ids, timestamps, base_alpha, base_thr, base_sust, float(co))
        r["swept_param"] = "cooldown_seconds"
        sweep_rows.append(r)

    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(metrics_dir / "atds_sensitivity_1d.csv", index=False)

    # Line plots for 1D sweeps (4 subplots)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    param_specs = [
        ("alpha", "Smoothing Factor ($\\alpha$)", axes[0, 0]),
        ("threshold", "Detection Threshold ($\\tau_{ATDS}$)", axes[0, 1]),
        ("sustained_seconds", "Sustained Duration (s)", axes[1, 0]),
        ("cooldown_seconds", "Cooldown Period (s)", axes[1, 1]),
    ]
    for pkey, xlabel, ax in param_specs:
        sub = df_sweep[df_sweep["swept_param"] == pkey]
        ax.plot(sub[pkey], sub["f1"], marker="o", label="F1-Score", color="#1f77b4")
        ax.plot(sub[pkey], sub["false_alarm_rate"], marker="s", label="False-Alarm Rate", color="#d62728")
        ax2 = ax.twinx()
        if pkey == "cooldown_seconds":
            ax2.plot(sub[pkey], sub["total_alerts"], marker="^", linestyle="--", label="Total Alerts", color="#2ca02c")
            ax2.set_ylabel("Total Alerts", color="#2ca02c")
        else:
            ax2.plot(sub[pkey], sub["mean_detection_delay_sec"], marker="^", linestyle="--", label="Detection Delay (s)", color="#2ca02c")
            ax2.set_ylabel("Detection Delay (s)", color="#2ca02c")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Score / Rate")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("ATDS Parameter Sensitivity Analysis (NTHU-DDD Test Subject 005)", fontsize=13)
    fig.tight_layout()
    fig.savefig(plots_dir / "atds_sensitivity_lines.png", dpi=300)
    fig.savefig(plots_dir / "atds_sensitivity_lines.pdf")
    plt.close(fig)

    # 2. 2D Heatmap over (alpha x threshold)
    grid_rows = []
    for a in sweep["alphas"]:
        for th in sweep["thresholds"]:
            grid_rows.append(
                _evaluate_atds_metrics(probs, y_test, segment_ids, timestamps, float(a), float(th), base_sust, base_cool)
            )
    df_heat = pd.DataFrame(grid_rows)
    df_heat.to_csv(metrics_dir / "atds_sensitivity_grid.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, col, title, cmap in [
        (axes[0], "f1", "ATDS F1-Score", "YlGnBu"),
        (axes[1], "false_alarm_rate", "False-Alarm Rate", "YlOrRd"),
        (axes[2], "mean_detection_delay_sec", "Mean Detection Delay (s)", "viridis"),
    ]:
        piv = df_heat.pivot(index="alpha", columns="threshold", values=col)
        sns.heatmap(piv, annot=True, fmt=".2f", cmap=cmap, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Threshold ($\\tau_{ATDS}$)")
        ax.set_ylabel("Smoothing ($\\alpha$)")
    fig.tight_layout()
    fig.savefig(plots_dir / "atds_sensitivity_heatmaps.png", dpi=300)
    fig.savefig(plots_dir / "atds_sensitivity_heatmaps.pdf")
    plt.close(fig)

    default_res = _evaluate_atds_metrics(probs, y_test, segment_ids, timestamps, base_alpha, base_thr, base_sust, base_cool)
    save_json(default_res, metrics_dir / "atds_default_test_metrics.json")
    print("=== STAGE 4: ATDS SENSITIVITY COMPLETE ===")
    print("Default ATDS test metrics:", default_res)


if __name__ == "__main__":
    main()
