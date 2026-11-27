"""
Stage 5 CLI: Full evaluation, ROC curves, confusion matrices, statistical significance,
real & synthetic robustness breakdown, and MRL Eye CNN cross-check summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset_windows import _extract_windows_for_indices
from src.features import FEATURE_NAMES_21, TemporalFeatureState
from src.landmarks import MediaPipeLandmarkExtractor
from src.metrics import compute_classification_metrics, paired_bootstrap_significance, save_latex_table
from src.models.sequence_models import GRUEncoder
from src.utils import load_config, resolve_path, save_json, set_all_seeds


def _apply_synthetic_corruption(frame: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    if mode == "synthetic_low_light":
        return cv2.convertScaleAbs(frame, alpha=0.45, beta=-25)
    if mode == "synthetic_gaussian_noise":
        noise = rng.normal(0.0, 20.0, size=frame.shape).astype(np.float32)
        return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if mode == "synthetic_occlusion_patch":
        out = frame.copy()
        h, w = out.shape[:2]
        pw, ph = int(w * 0.16), int(h * 0.14)
        cx = int(rng.integers(int(w * 0.30), int(w * 0.70) - pw))
        cy = int(rng.integers(int(h * 0.28), int(h * 0.72) - ph))
        out[cy : cy + ph, cx : cx + pw] = 0
        return out
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: Evaluate metrics, plots, significance, robustness.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--max-synth-frames", type=int, default=1200, help="Frames from test subject for synthetic corruption re-extraction.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_all_seeds(int(cfg["project"]["primary_seed"]))

    results_dir = resolve_path(cfg["paths"]["results_dir"])
    preds_dir = results_dir / "predictions"
    metrics_dir = results_dir / "metrics"
    tables_dir = results_dir / "tables"
    plots_dir = results_dir / "plots"
    models_dir = results_dir / "models"

    npz = np.load(preds_dir / "primary_test_predictions.npz")
    y_test = npz["y_test"]
    meta_test = pd.read_csv(preds_dir / "test_window_metadata.csv")
    with open(preds_dir / "primary_thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    model_names = [k.replace("prob__", "") for k in npz.files if k.startswith("prob__")]
    probs_map = {m: npz[f"prob__{m}"] for m in model_names}

    # 1. ROC Curves (all 7 models)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for m in model_names:
        y_p = probs_map[m]
        fpr, tpr, _ = roc_curve(y_test, y_p)
        auc_val = roc_auc_score(y_test, y_p)
        lw = 2.6 if "Proposed" in m else 1.5
        ls = "-" if "Proposed" in m else "--"
        ax.plot(fpr, tpr, linewidth=lw, linestyle=ls, label=f"{m} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves on Held-Out NTHU-DDD Test Driver (Subject 005)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "roc_curves.png", dpi=300)
    fig.savefig(plots_dir / "roc_curves.pdf")
    plt.close(fig)

    # 2. Confusion Matrices grid
    n_m = len(model_names)
    cols = 4
    rows = (n_m + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.8 * rows))
    axes_flat = axes.ravel()
    for idx, m in enumerate(model_names):
        cm = confusion_matrix(y_test, (probs_map[m] >= thresholds[m]).astype(int), labels=[0, 1])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Alert", "Drowsy"])
        disp.plot(ax=axes_flat[idx], cmap="Blues", colorbar=False, values_format="d")
        axes_flat[idx].set_title(m, fontsize=10)
    for j in range(n_m, len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle("Confusion Matrices on Held-Out NTHU-DDD Test Subject 005", fontsize=13)
    fig.tight_layout()
    fig.savefig(plots_dir / "confusion_matrices.png", dpi=300)
    fig.savefig(plots_dir / "confusion_matrices.pdf")
    plt.close(fig)

    # 3. Statistical Significance (Proposed vs each baseline)
    prop_name = "GRU+XGBoost (Proposed)"
    seg_ids = meta_test["segment_id"].to_numpy()
    sig_rows = []
    for m in model_names:
        if m == prop_name:
            continue
        res = paired_bootstrap_significance(
            y_true=y_test,
            prob_proposed=probs_map[prop_name],
            thr_proposed=thresholds[prop_name],
            prob_baseline=probs_map[m],
            thr_baseline=thresholds[m],
            segment_ids=seg_ids,
            n_bootstrap=1000,
            seed=int(cfg["project"]["primary_seed"]),
        )
        sig_rows.append(
            {
                "Baseline": m,
                "Delta_F1_Mean": round(res["mean_f1_diff"], 4),
                "Delta_F1_95CI": f"[{res['f1_diff_ci95_low']:.4f}, {res['f1_diff_ci95_high']:.4f}]",
                "Delta_AUC_Mean": round(res["mean_auc_diff"], 4),
                "Delta_AUC_95CI": f"[{res['auc_diff_ci95_low']:.4f}, {res['auc_diff_ci95_high']:.4f}]",
                "Paired_t_p": f"{res['paired_t_pvalue']:.4e}",
                "Wilcoxon_p": f"{res['wilcoxon_pvalue']:.4e}",
            }
        )
    df_sig = pd.DataFrame(sig_rows)
    df_sig.to_csv(tables_dir / "statistical_significance.csv", index=False)
    save_latex_table(
        df_sig,
        tables_dir / "statistical_significance.tex",
        caption="Segment-block bootstrap (1000 resamples) and paired statistical tests comparing Proposed GRU+XGBoost against each baseline.",
        label="tab:statistical_significance",
    )

    # 4. Robustness Breakdown (Real NTHU-DDD scenarios + Clearly Labeled Synthetic Augmentations)
    rob_rows = []
    # Real eyewear breakdown on test subject 005
    for ew in sorted(meta_test["eyewear"].unique()):
        mask = (meta_test["eyewear"] == ew).to_numpy()
        m = compute_classification_metrics(y_test[mask], probs_map[prop_name][mask], thresholds[prop_name])
        rob_rows.append({"Source": "Real (NTHU-DDD)", "Category": "Eyewear", "Condition": ew, "Windows": int(mask.sum()), **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}})

    # Real behavior / head-movement breakdown on test subject 005
    for beh in sorted(meta_test["behavior"].unique()):
        mask = (meta_test["behavior"] == beh).to_numpy()
        m = compute_classification_metrics(y_test[mask], probs_map[prop_name][mask], thresholds[prop_name])
        rob_rows.append({"Source": "Real (NTHU-DDD)", "Category": "Behavior / Movement", "Condition": beh, "Windows": int(mask.sum()), **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}})

    # Load trained proposed model + scaler for synthetic robustness evaluation on real test frames
    scaler = joblib.load(models_dir / "scaler.pkl")
    ckpt = torch.load(models_dir / "proposed_gru_encoder.pt", map_location="cpu", weights_only=True)
    gru = GRUEncoder(ckpt["input_dim"], ckpt["hidden_dim"], ckpt["num_layers"], ckpt["dropout"])
    gru.load_state_dict(ckpt["model_state_dict"])
    gru.eval()
    xgb_head = xgb.XGBClassifier()
    xgb_head.load_model(str(models_dir / "proposed_xgb_head.json"))
    prop_thr = float(ckpt["threshold"])

    df_full = pd.read_csv(resolve_path(cfg["paths"]["manifests_dir"]) / "nthu_full_frames.csv")
    df_test_frames = df_full[df_full["split"] == "test"].copy()
    # Select balanced contiguous test segments >= 45 frames up to args.max_synth_frames
    elig_segs = df_test_frames[df_test_frames["segment_length"] >= 45]
    chosen_seg_ids = []
    acc_frames = 0
    for lbl in (0, 1):
        for sid, grp in elig_segs[elig_segs["label"] == lbl].groupby("segment_id"):
            if acc_frames >= args.max_synth_frames and len(chosen_seg_ids) >= 4:
                break
            chosen_seg_ids.append(sid)
            acc_frames += len(grp)
            if len([s for s in chosen_seg_ids if elig_segs.loc[elig_segs["segment_id"] == s, "label"].iloc[0] == lbl]) >= 4:
                break
    df_synth_sub = df_test_frames[df_test_frames["segment_id"].isin(chosen_seg_ids)].sort_values(["clip_id", "frame_idx"]).reset_index(drop=True)

    feat_cfg = cfg["features"]
    nominal_fps = float(cfg["data_prep"]["nominal_fps"])
    w_len = int(cfg["data_prep"]["default_window_length"])
    s_ev = int(cfg["data_prep"]["stride_eval"])

    rng = np.random.default_rng(int(cfg["project"]["primary_seed"]))
    with MediaPipeLandmarkExtractor(model_asset_path=cfg["paths"]["face_landmarker_task"]) as extractor:
        for cond in ("clean_subset_ref", "synthetic_low_light", "synthetic_gaussian_noise", "synthetic_occlusion_patch"):
            state = TemporalFeatureState(
                ear_threshold=float(feat_cfg["ear_threshold"]),
                mar_threshold=float(feat_cfg["mar_threshold"]),
                ear_consec_frames=int(feat_cfg["ear_consec_frames"]),
                perclos_window_sec=float(feat_cfg["perclos_window_sec"]),
                rolling_window_frames=int(feat_cfg["rolling_window_frames"]),
                max_missing_streak=int(feat_cfg["max_missing_streak"]),
            )
            n_f = len(df_synth_sub)
            f_mat = np.zeros((n_f, 21), dtype=np.float32)
            g_mat = np.zeros((n_f, 22, 3), dtype=np.float32)
            det_arr = np.zeros(n_f, dtype=np.uint8)
            prev_seg = None
            for i, row in enumerate(df_synth_sub.itertuples(index=False)):
                if row.segment_id != prev_seg:
                    state.reset()
                    prev_seg = row.segment_id
                fr = cv2.imread(row.path)
                if cond != "clean_subset_ref":
                    fr = _apply_synthetic_corruption(fr, cond, rng)
                lms = extractor.extract(fr)
                vec, gn, ok = state.step(lms, fr.shape[1], fr.shape[0], float(row.frame_idx) / nominal_fps)
                f_mat[i] = vec
                g_mat[i] = gn
                det_arr[i] = 1 if ok else 0

            X_c, _, y_c, _ = _extract_windows_for_indices(
                np.ones(n_f, dtype=bool),
                f_mat,
                g_mat,
                df_synth_sub["segment_id"].to_numpy(),
                df_synth_sub["subject_id"].astype(str).to_numpy(),
                df_synth_sub["clip_id"].astype(str).to_numpy(),
                df_synth_sub["frame_idx"].to_numpy(),
                df_synth_sub["label"].to_numpy(),
                df_synth_sub["eyewear"].astype(str).to_numpy(),
                df_synth_sub["behavior"].astype(str).to_numpy(),
                w_len,
                s_ev,
            )
            X_c_norm = scaler.transform(X_c.reshape(-1, 21)).reshape(X_c.shape).astype(np.float32)
            with torch.no_grad():
                _, emb = gru(torch.tensor(X_c_norm, dtype=torch.float32))
            hybrid = np.hstack([emb.numpy(), X_c_norm[:, -1, :], np.mean(X_c_norm, axis=1)])
            p_c = xgb_head.predict_proba(hybrid)[:, 1]
            mc = compute_classification_metrics(y_c, p_c, prop_thr)
            src_label = "Real (Clean Ref Subset)" if cond == "clean_subset_ref" else "Synthetic Augmentation"
            rob_rows.append(
                {
                    "Source": src_label,
                    "Category": "Lighting / Noise / Occlusion",
                    "Condition": cond,
                    "Windows": int(len(y_c)),
                    "Face_Detect_Rate": round(float(det_arr.mean()), 4),
                    **{k: round(v, 4) if isinstance(v, float) else v for k, v in mc.items()},
                }
            )

    df_rob = pd.DataFrame(rob_rows)
    df_rob.to_csv(tables_dir / "robustness_breakdown.csv", index=False)
    save_latex_table(
        df_rob[["Source", "Category", "Condition", "Windows", "accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]],
        tables_dir / "robustness_breakdown.tex",
        caption="Robustness breakdown across real NTHU-DDD eyewear/behavior labels and clearly labeled synthetic augmentations.",
        label="tab:robustness",
    )

    # 5. MRL Eye Dataset cross-check (eye-state CNN component ONLY)
    legacy_root = resolve_path(cfg["paths"]["legacy_repo_root"])
    mrl_cnn_path = legacy_root / "results" / "metrics" / "mrl_eye_cnn_report.json"
    mrl_ens_path = legacy_root / "results" / "metrics" / "mrl_eye_ensemble_report.json"
    mrl_summary = {
        "scope_disclaimer": (
            "MRL Eye Dataset is used ONLY to cross-check the auxiliary eye-state CNN component "
            "(open vs. closed eye crop classification) on its 22 train / 8 val / 7 test subject-disjoint split. "
            "It is NOT used as evidence of temporal driver drowsiness detection."
        ),
        "available_in_legacy_repo": mrl_cnn_path.is_file(),
    }
    if mrl_cnn_path.is_file():
        with open(mrl_cnn_path, "r", encoding="utf-8") as f:
            mrl_summary["mrl_eye_cnn"] = json.load(f).get("test", {})
    if mrl_ens_path.is_file():
        with open(mrl_ens_path, "r", encoding="utf-8") as f:
            mrl_summary["mrl_eye_tta_and_ensemble"] = json.load(f).get("selected_live_eye_state_configuration", {})
    save_json(mrl_summary, metrics_dir / "mrl_eye_crosscheck.json")

    print("=== STAGE 5: EVALUATION, ROBUSTNESS & SIGNIFICANCE COMPLETE ===")


if __name__ == "__main__":
    main()
