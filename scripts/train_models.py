"""
Stage 3 CLI: Train proposed model & all 6 baselines across 3 seeds,
run (layers x hidden_dim x window_length) hyperparameter grid search,
run feature-group ablation + XGBoost gain/SHAP analysis, and run 4-fold LOSO CV.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset_windows import load_window_dataset
from src.features import FEATURE_NAMES_21
from src.metrics import compute_classification_metrics, save_latex_table
from src.models.sequence_models import (
    GRUEncoder,
    HandcraftedStatsXGBoost,
    HybridGRUXGBoost,
    LSTMEncoder,
    STGCNEncoder,
    TCNEncoder,
    TemporalTransformerEncoder,
    TorchSequenceWrapper,
)
from src.utils import get_system_metadata, load_config, resolve_path, save_json, set_all_seeds


def _build_all_models(cfg: dict[str, Any], seed: int, input_dim: int = 21) -> dict[str, tuple[str, Any]]:
    gcfg = cfg["models"]["gru"]
    xcfg = cfg["models"]["xgboost"]
    hidden_dim = int(gcfg["hidden_dim"])
    num_layers = int(gcfg["num_layers"])
    dropout = float(gcfg["dropout"])

    def make_wrapper(module):
        return TorchSequenceWrapper(
            module=module,
            lr=float(gcfg["lr"]),
            weight_decay=float(gcfg["weight_decay"]),
            epochs=int(gcfg["epochs"]),
            batch_size=int(gcfg["batch_size"]),
            patience=int(gcfg["patience"]),
            seed=seed,
        )

    return {
        "GRU+XGBoost (Proposed)": (
            "features",
            HybridGRUXGBoost(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                gru_cfg=gcfg,
                xgb_cfg=xcfg,
                seed=seed,
            ),
        ),
        "Plain GRU": ("features", make_wrapper(GRUEncoder(input_dim, hidden_dim, num_layers, dropout))),
        "LSTM": ("features", make_wrapper(LSTMEncoder(input_dim, hidden_dim, num_layers, dropout))),
        "1D-TCN": ("features", make_wrapper(TCNEncoder(input_dim, hidden_dim, dropout))),
        "XGBoost (Window Stats)": ("features", HandcraftedStatsXGBoost(xcfg, seed=seed)),
        "ST-GCN (22-Node Graph)": ("graph", make_wrapper(STGCNEncoder(3, hidden_dim, 22, dropout))),
        "Temporal Transformer": (
            "features",
            make_wrapper(TemporalTransformerEncoder(input_dim, d_model=hidden_dim, nhead=4, num_layers=2, dropout=dropout)),
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Train models, 3-seed comparison, grid search, SHAP, LOSO.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.set_num_threads(int(cfg["project"]["num_threads"]))

    npz_path = str(resolve_path(cfg["paths"]["features_dir"]) / "nthu_all_features.npz")
    budget_csv = str(resolve_path(cfg["paths"]["manifests_dir"]) / "nthu_budget900_frames.csv")
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    models_dir = results_dir / "models"
    metrics_dir = results_dir / "metrics"
    tables_dir = results_dir / "tables"
    plots_dir = results_dir / "plots"
    preds_dir = results_dir / "predictions"
    for d in (models_dir, metrics_dir, tables_dir, plots_dir, preds_dir):
        d.mkdir(parents=True, exist_ok=True)

    split_cfg = cfg["data_prep"]["split"]
    tr_subjs = split_cfg["train_subjects"]
    val_subjs = split_cfg["val_subjects"]
    te_subjs = split_cfg["test_subjects"]
    w_default = int(cfg["data_prep"]["default_window_length"])
    s_tr = int(cfg["data_prep"]["stride_train"])
    s_ev = int(cfg["data_prep"]["stride_eval"])
    seeds = [int(s) for s in cfg["project"]["seeds"]]
    primary_seed = int(cfg["project"]["primary_seed"])

    print("=== STAGE 3: LOADING DEFAULT W=30 WINDOWS (~900 BUDGET) ===", flush=True)
    data = load_window_dataset(
        npz_path=npz_path,
        budget_manifest_csv=budget_csv,
        train_subjects=tr_subjs,
        val_subjects=val_subjs,
        test_subjects=te_subjs,
        window_length=w_default,
        stride_train=s_tr,
        stride_eval=s_ev,
        use_budget_for_train=True,
    )
    print(f"Train={data.X_train.shape}, Val={data.X_val.shape}, Test={data.X_test.shape}", flush=True)

    # Save scaler & test metadata
    joblib.dump(data.scaler, models_dir / "scaler.pkl")
    data.meta_test.to_csv(preds_dir / "test_window_metadata.csv", index=False)

    # 1. Multi-seed comparison of all 7 models
    per_seed_rows = []
    primary_test_probs = {}
    primary_test_thresholds = {}
    primary_models = {}

    for seed in seeds:
        print(f"\n--- Training all 7 models (seed={seed}) ---", flush=True)
        set_all_seeds(seed)
        models = _build_all_models(cfg, seed=seed, input_dim=data.X_train.shape[-1])
        for model_name, (input_kind, model) in models.items():
            X_tr_in = data.G_train if input_kind == "graph" else data.X_train
            X_val_in = data.G_val if input_kind == "graph" else data.X_val
            X_te_in = data.G_test if input_kind == "graph" else data.X_test

            model.fit(X_tr_in, data.y_train, X_val_in, data.y_val)
            probs = model.predict_proba(X_te_in)
            m = compute_classification_metrics(data.y_test, probs, threshold=model.threshold)
            m.update({"model": model_name, "seed": seed, "train_time_sec": round(model.train_time_sec, 3)})
            per_seed_rows.append(m)
            print(
                f"  {model_name:<26} | Acc={m['accuracy']:.4f} F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} Spec={m['specificity']:.4f} ({m['train_time_sec']:.2f}s)",
                flush=True,
            )

            if seed == primary_seed:
                primary_test_probs[model_name] = probs
                primary_test_thresholds[model_name] = float(model.threshold)
                primary_models[model_name] = model

                # Save artifacts for primary seed
                safe_name = model_name.lower().replace(" ", "_").replace("+", "_").replace("(", "").replace(")", "").replace("-", "_")
                if isinstance(model, HybridGRUXGBoost):
                    torch.save(
                        {
                            "model_state_dict": model.gru_wrapper.module.state_dict(),
                            "input_dim": 21,
                            "hidden_dim": int(cfg["models"]["gru"]["hidden_dim"]),
                            "num_layers": int(cfg["models"]["gru"]["num_layers"]),
                            "dropout": float(cfg["models"]["gru"]["dropout"]),
                            "threshold": float(model.threshold),
                            "seed": seed,
                        },
                        models_dir / "proposed_gru_encoder.pt",
                    )
                    model.xgb.save_model(str(models_dir / "proposed_xgb_head.json"))
                elif isinstance(model, HandcraftedStatsXGBoost):
                    model.xgb.save_model(str(models_dir / "baseline_stats_xgb.json"))
                elif isinstance(model, TorchSequenceWrapper):
                    torch.save(
                        {"model_state_dict": model.module.state_dict(), "threshold": float(model.threshold), "seed": seed},
                        models_dir / f"baseline_{safe_name}.pt",
                    )

    df_per_seed = pd.DataFrame(per_seed_rows)
    df_per_seed.to_csv(metrics_dir / "model_comparison_per_seed.csv", index=False)

    # Save primary seed predictions for Stage 4 & Stage 5
    np.savez_compressed(
        preds_dir / "primary_test_predictions.npz",
        y_test=data.y_test,
        **{f"prob__{k}": v for k, v in primary_test_probs.items()},
    )
    save_json(primary_test_thresholds, preds_dir / "primary_thresholds.json")

    # Aggregate Mean +/- Std summary across seeds
    metric_cols = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "train_time_sec"]
    agg_rows = []
    model_order = list(_build_all_models(cfg, seed=primary_seed).keys())
    for mname in model_order:
        sub = df_per_seed[df_per_seed["model"] == mname]
        row = {"Model": mname}
        for c in metric_cols:
            mu = float(sub[c].mean())
            sd = float(sub[c].std(ddof=1)) if len(sub) > 1 else 0.0
            row[f"{c}_mean"] = round(mu, 4)
            row[f"{c}_std"] = round(sd, 4)
            row[c.upper()] = f"{mu:.4f} ± {sd:.4f}"
        # Confusion matrix from primary seed
        p_row = sub[sub["seed"] == primary_seed].iloc[0]
        row["TN"] = int(p_row["tn"])
        row["FP"] = int(p_row["fp"])
        row["FN"] = int(p_row["fn"])
        row["TP"] = int(p_row["tp"])
        agg_rows.append(row)

    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(tables_dir / "model_comparison.csv", index=False)
    save_latex_table(
        df_agg[["Model", "ACCURACY", "PRECISION", "RECALL", "SPECIFICITY", "F1", "ROC_AUC"]],
        tables_dir / "model_comparison.tex",
        caption="Subject-disjoint NTHU-DDD comparison (Mean $\\pm$ Std across 3 seeds, 900-frame contiguous training budget).",
        label="tab:model_comparison",
    )

    # 2. Hyperparameter Grid Search: layers {1,2,3} x hidden {32,64,128} x window {15,30,45}
    print("\n=== RUNNING HYPERPARAMETER GRID SEARCH (3 x 3 x 3 = 27 configs) ===", flush=True)
    grid_cfg = cfg["models"]["grid_search"]
    grid_gru_cfg = {**cfg["models"]["gru"], "epochs": 12, "patience": 4}
    grid_rows = []
    for w_len in grid_cfg["window_lengths"]:
        w_len = int(w_len)
        w_data = (
            data
            if w_len == w_default
            else load_window_dataset(
                npz_path=npz_path,
                budget_manifest_csv=budget_csv,
                train_subjects=tr_subjs,
                val_subjects=val_subjs,
                test_subjects=te_subjs,
                window_length=w_len,
                stride_train=s_tr,
                stride_eval=s_ev,
                use_budget_for_train=True,
            )
        )
        for n_layers in grid_cfg["layers"]:
            for h_dim in grid_cfg["hidden_dims"]:
                set_all_seeds(primary_seed)
                m_grid = HybridGRUXGBoost(
                    input_dim=21,
                    hidden_dim=int(h_dim),
                    num_layers=int(n_layers),
                    dropout=float(cfg["models"]["gru"]["dropout"]),
                    gru_cfg=grid_gru_cfg,
                    xgb_cfg=cfg["models"]["xgboost"],
                    seed=primary_seed,
                )
                m_grid.fit(w_data.X_train, w_data.y_train, w_data.X_val, w_data.y_val)
                val_m = compute_classification_metrics(w_data.y_val, m_grid.predict_proba(w_data.X_val), m_grid.threshold)
                test_m = compute_classification_metrics(w_data.y_test, m_grid.predict_proba(w_data.X_test), m_grid.threshold)
                n_params = sum(p.numel() for p in m_grid.gru_wrapper.module.parameters())
                grid_rows.append(
                    {
                        "window_length": w_len,
                        "num_layers": int(n_layers),
                        "hidden_dim": int(h_dim),
                        "gru_params": int(n_params),
                        "val_f1": round(val_m["f1"], 4),
                        "val_auc": round(val_m["roc_auc"], 4),
                        "test_accuracy": round(test_m["accuracy"], 4),
                        "test_f1": round(test_m["f1"], 4),
                        "test_auc": round(test_m["roc_auc"], 4),
                        "train_time_sec": round(m_grid.train_time_sec, 2),
                    }
                )
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(tables_dir / "hyperparameter_grid.csv", index=False)
    save_latex_table(
        df_grid,
        tables_dir / "hyperparameter_grid.tex",
        caption="Hyperparameter grid search over GRU layers, hidden dimension, and temporal window length.",
        label="tab:hyperparam_grid",
    )

    # 3. Feature-Group Ablation + XGBoost Gain & SHAP Analysis
    print("\n=== RUNNING FEATURE-GROUP ABLATION & SHAP ANALYSIS ===", flush=True)
    feature_groups = {
        "Eye Only (7)": list(range(0, 7)),
        "Eye + Mouth (10)": list(range(0, 10)),
        "Eye + Mouth + Head Pose (16)": list(range(0, 16)),
        "All 21 Landmark Features": list(range(0, 21)),
    }
    feat_ab_rows = []
    for gname, idxs in feature_groups.items():
        set_all_seeds(primary_seed)
        m_sub = HybridGRUXGBoost(
            input_dim=len(idxs),
            hidden_dim=int(cfg["models"]["gru"]["hidden_dim"]),
            num_layers=int(cfg["models"]["gru"]["num_layers"]),
            dropout=float(cfg["models"]["gru"]["dropout"]),
            gru_cfg=cfg["models"]["gru"],
            xgb_cfg=cfg["models"]["xgboost"],
            seed=primary_seed,
        )
        m_sub.fit(data.X_train[:, :, idxs], data.y_train, data.X_val[:, :, idxs], data.y_val)
        tm = compute_classification_metrics(data.y_test, m_sub.predict_proba(data.X_test[:, :, idxs]), m_sub.threshold)
        feat_ab_rows.append(
            {
                "Feature_Set": gname,
                "Num_Features": len(idxs),
                "Accuracy": round(tm["accuracy"], 4),
                "Precision": round(tm["precision"], 4),
                "Recall": round(tm["recall"], 4),
                "Specificity": round(tm["specificity"], 4),
                "F1": round(tm["f1"], 4),
                "ROC_AUC": round(tm["roc_auc"], 4),
            }
        )
    df_feat_ab = pd.DataFrame(feat_ab_rows)
    df_feat_ab.to_csv(tables_dir / "feature_ablation.csv", index=False)

    # SHAP & XGBoost gain on proposed HybridGRUXGBoost (64 latent + 21 last-frame features)
    prop_model: HybridGRUXGBoost = primary_models["GRU+XGBoost (Proposed)"]
    h_test = prop_model._hybrid_features(data.X_test)
    hybrid_names = (
        [f"gru_latent_{i}" for i in range(int(cfg["models"]["gru"]["hidden_dim"]))]
        + [f"last_{n}" for n in FEATURE_NAMES_21]
        + [f"mean_{n}" for n in FEATURE_NAMES_21]
    )
    gain_scores = prop_model.xgb.get_booster().get_score(importance_type="gain")
    explainer = shap.TreeExplainer(prop_model.xgb)
    shap_vals = explainer.shap_values(h_test)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)

    df_shap = pd.DataFrame(
        {
            "feature": hybrid_names,
            "mean_abs_shap": mean_abs_shap,
            "xgb_gain": [gain_scores.get(f"f{i}", 0.0) for i in range(len(hybrid_names))],
        }
    ).sort_values("mean_abs_shap", ascending=False)
    df_shap.to_csv(metrics_dir / "shap_hybrid_importance.csv", index=False)

    # Also compute SHAP directly on the 21 handcrafted stats (aggregating across the 5 stats per feature)
    stats_xgb: HandcraftedStatsXGBoost = primary_models["XGBoost (Window Stats)"]
    from src.models.sequence_models import summarize_window_stats
    stat_x_test = summarize_window_stats(data.X_test)
    stat_explainer = shap.TreeExplainer(stats_xgb.xgb)
    stat_shap = np.abs(stat_explainer.shap_values(stat_x_test)).mean(axis=0)
    # Sum importance across [mean, std, min, max, delta] per 21 raw feature
    per_feat_21_shap = np.zeros(21, dtype=float)
    for k in range(5):
        per_feat_21_shap += stat_shap[k * 21 : (k + 1) * 21]
    df_21_imp = pd.DataFrame(
        {"feature": FEATURE_NAMES_21, "aggregated_mean_abs_shap": per_feat_21_shap}
    ).sort_values("aggregated_mean_abs_shap", ascending=False)
    df_21_imp.to_csv(metrics_dir / "feature_21_importance.csv", index=False)

    # Save top-20 SHAP bar plot (PNG + PDF)
    top20 = df_21_imp.head(21).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top20["feature"], top20["aggregated_mean_abs_shap"], color="#2b5c8f")
    ax.set_xlabel("Aggregated Mean |SHAP Value| (Window Summary Statistics)")
    ax.set_title("21-Dimensional Facial Landmark Feature Importance (NTHU-DDD Test)")
    fig.tight_layout()
    fig.savefig(plots_dir / "feature_importance_21.png", dpi=300)
    fig.savefig(plots_dir / "feature_importance_21.pdf")
    plt.close(fig)

    # 4. 4-Fold Leave-One-Subject-Out (LOSO) Cross-Validation
    print("\n=== RUNNING 4-FOLD LOSO CROSS-VALIDATION ===", flush=True)
    import json
    with open(results_dir / "splits" / "loso_splits.json", "r", encoding="utf-8") as f:
        loso_cfg = json.load(f)

    loso_cfg_override = {
        **cfg,
        "models": {
            **cfg["models"],
            "gru": {**cfg["models"]["gru"], "epochs": 10, "batch_size": 128, "patience": 4},
        },
    }
    loso_rows = []
    for fold in loso_cfg["folds"]:
        fold_data = load_window_dataset(
            npz_path=npz_path,
            budget_manifest_csv=None,
            train_subjects=fold["train_subjects"],
            val_subjects=fold["val_subjects"],
            test_subjects=fold["test_subjects"],
            window_length=w_default,
            stride_train=4,
            stride_eval=2,
            use_budget_for_train=False,
        )
        set_all_seeds(primary_seed)
        loso_models = _build_all_models(loso_cfg_override, seed=primary_seed, input_dim=21)
        for mname, (kind, mdl) in loso_models.items():
            xtr = fold_data.G_train if kind == "graph" else fold_data.X_train
            xval = fold_data.G_val if kind == "graph" else fold_data.X_val
            xte = fold_data.G_test if kind == "graph" else fold_data.X_test
            mdl.fit(xtr, fold_data.y_train, xval, fold_data.y_val)
            probs = mdl.predict_proba(xte)
            m = compute_classification_metrics(fold_data.y_test, probs, mdl.threshold)
            m.update({"fold": fold["fold"], "test_subject": fold["test_subjects"][0], "model": mname})
            loso_rows.append(m)
        print(f"  Completed LOSO Fold {fold['fold']} (held-out subject {fold['test_subjects'][0]})", flush=True)

    df_loso = pd.DataFrame(loso_rows)
    df_loso.to_csv(metrics_dir / "loso_per_fold.csv", index=False)
    loso_summary = []
    for mname in model_order:
        sub = df_loso[df_loso["model"] == mname]
        loso_summary.append(
            {
                "Model": mname,
                "Accuracy": f"{sub['accuracy'].mean():.4f} ± {sub['accuracy'].std(ddof=1):.4f}",
                "F1": f"{sub['f1'].mean():.4f} ± {sub['f1'].std(ddof=1):.4f}",
                "ROC_AUC": f"{sub['roc_auc'].mean():.4f} ± {sub['roc_auc'].std(ddof=1):.4f}",
                "Specificity": f"{sub['specificity'].mean():.4f} ± {sub['specificity'].std(ddof=1):.4f}",
            }
        )
    df_loso_sum = pd.DataFrame(loso_summary)
    df_loso_sum.to_csv(tables_dir / "loso_summary.csv", index=False)
    save_latex_table(
        df_loso_sum,
        tables_dir / "loso_summary.tex",
        caption="4-Fold Leave-One-Subject-Out (LOSO) cross-validation across all NTHU-DDD drivers (001, 002, 005, 006).",
        label="tab:loso_summary",
    )

    # Log hardware & training details
    hw_meta = get_system_metadata(num_threads=int(cfg["project"]["num_threads"]))
    total_train_sec = float(df_per_seed["train_time_sec"].sum())
    save_json(
        {
            "hardware": hw_meta,
            "total_3seed_comparison_train_time_sec": round(total_train_sec, 2),
            "note": "All models trained on CPU (no CUDA GPU present on this machine).",
        },
        metrics_dir / "training_hardware_and_time.json",
    )
    print("\n=== STAGE 3 COMPLETE ===")


if __name__ == "__main__":
    main()
