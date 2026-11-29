"""
Stage 6 CLI: Reproducible CPU latency, memory, model size, thermal, and FPS profiling
across every pipeline stage and available models (supports both Laptop and Raspberry Pi 5).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.atds import AdaptiveTemporalDrowsinessScore
from src.features import TemporalFeatureState
from src.landmarks import MediaPipeLandmarkExtractor
from src.metrics import save_latex_table
from src.models.sequence_models import (
    GRUEncoder,
    LSTMEncoder,
    STGCNEncoder,
    TCNEncoder,
    TemporalTransformerEncoder,
    summarize_window_stats,
)
from src.utils import get_system_metadata, load_config, resolve_path, save_json, to_repo_relative


def _latency_stats(ms_samples: list[float]) -> dict[str, float]:
    arr = np.asarray(ms_samples, dtype=float)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "fps_equivalent": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def _read_pi_thermals() -> dict[str, str | float | None]:
    """Read CPU temperature and throttling flags when running on Raspberry Pi / Linux."""
    info: dict[str, str | float | None] = {
        "cpu_temp_c": None,
        "vcgencmd_temp": None,
        "vcgencmd_throttled": None,
    }
    if shutil.which("vcgencmd"):
        try:
            t_out = subprocess.check_output(["vcgencmd", "measure_temp"], text=True, timeout=2).strip()
            info["vcgencmd_temp"] = t_out
            if "=" in t_out and "'C" in t_out:
                info["cpu_temp_c"] = float(t_out.split("=")[1].split("'")[0])
        except Exception:
            pass
        try:
            info["vcgencmd_throttled"] = subprocess.check_output(["vcgencmd", "get_throttled"], text=True, timeout=2).strip()
        except Exception:
            pass
    elif Path("/sys/class/thermal/thermal_zone0/temp").is_file():
        try:
            milli = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip())
            info["cpu_temp_c"] = round(milli / 1000.0, 2)
        except Exception:
            pass
    return info


def _load_sample_frame(cfg: dict, image_override: str | None) -> tuple[np.ndarray, str]:
    if image_override and Path(image_override).is_file():
        fr = cv2.imread(image_override)
        if fr is not None:
            return fr, image_override

    sample_cfg = cfg["paths"].get("sample_frame")
    if sample_cfg:
        sp = resolve_path(sample_cfg)
        if sp.is_file():
            fr = cv2.imread(str(sp))
            if fr is not None:
                return fr, str(sp)

    manifest_path = resolve_path(cfg["paths"]["manifests_dir"]) / "nthu_full_frames.csv"
    if manifest_path.is_file():
        df_manifest = pd.read_csv(manifest_path, dtype={"subject_id": str})
        candidate = df_manifest[df_manifest["split"] == "test"]["path"].iloc[0]
        if Path(candidate).is_file():
            fr = cv2.imread(candidate)
            if fr is not None:
                return fr, str(candidate)

    raise FileNotFoundError("No sample frame found. Pass --image or ensure assets/sample_frame.jpg exists.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6: Per-stage and per-model CPU efficiency profiling.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None, help="Output root directory (e.g., results/pi).")
    parser.add_argument("--image", type=str, default=None, help="Optional path to a 640x480 face image for profiling.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    n_threads = int(cfg["benchmark"]["cpu_threads"])
    torch.set_num_threads(n_threads)
    os.environ["OMP_NUM_THREADS"] = str(n_threads)

    warmup = int(cfg["benchmark"]["warmup_runs"])
    runs = int(cfg["benchmark"]["timed_runs"])

    results_dir = resolve_path(cfg["paths"]["results_dir"])
    models_dir = results_dir / "models"
    out_root = resolve_path(args.output_dir) if args.output_dir else results_dir
    metrics_dir = out_root / "metrics"
    tables_dir = out_root / "tables"
    plots_dir = out_root / "plots"
    for d in (metrics_dir, tables_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    sample_frame, sample_source = _load_sample_frame(cfg, args.image)
    h, w = sample_frame.shape[:2]

    scaler = joblib.load(models_dir / "scaler.pkl")
    ckpt_gru = torch.load(models_dir / "proposed_gru_encoder.pt", map_location="cpu", weights_only=True)
    gru_enc = GRUEncoder(ckpt_gru["input_dim"], ckpt_gru["hidden_dim"], ckpt_gru["num_layers"], ckpt_gru["dropout"])
    gru_enc.load_state_dict(ckpt_gru["model_state_dict"])
    gru_enc.eval()

    xgb_head = xgb.XGBClassifier()
    xgb_head.load_model(str(models_dir / "proposed_xgb_head.json"))

    feat_state = TemporalFeatureState()
    atds = AdaptiveTemporalDrowsinessScore(
        alpha=float(cfg["atds"]["alpha"]),
        threshold=float(cfg["atds"]["threshold"]),
        sustained_seconds=float(cfg["atds"]["sustained_seconds"]),
        cooldown_seconds=float(cfg["atds"]["cooldown_seconds"]),
    )
    seq_buf = np.zeros((1, 30, 21), dtype=np.float32)

    t_lm, t_feat, t_gru, t_xgb, t_atds, t_downstream, t_e2e = [], [], [], [], [], [], []
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 ** 2)
    thermal_before = _read_pi_thermals()

    with MediaPipeLandmarkExtractor(model_asset_path=cfg["paths"]["face_landmarker_task"]) as extractor:
        for i in range(warmup + runs):
            ts = i / 30.0
            t0 = time.perf_counter()
            lms = extractor.extract(sample_frame)
            t1 = time.perf_counter()

            vec, _, _ = feat_state.step(lms, w, h, ts)
            seq_buf[0, :-1, :] = seq_buf[0, 1:, :]
            seq_buf[0, -1, :] = scaler.transform(vec.reshape(1, -1))[0]
            t2 = time.perf_counter()

            with torch.no_grad():
                _, emb = gru_enc(torch.from_numpy(seq_buf))
                emb_np = emb.numpy()
            t3 = time.perf_counter()

            hybrid = np.hstack([emb_np, seq_buf[:, -1, :], np.mean(seq_buf, axis=1)])
            prob = float(xgb_head.predict_proba(hybrid)[0, 1])
            t4 = time.perf_counter()

            _ = atds.step(prob, ts)
            t5 = time.perf_counter()

            peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 ** 2))
            if i >= warmup:
                t_lm.append((t1 - t0) * 1000.0)
                t_feat.append((t2 - t1) * 1000.0)
                t_gru.append((t3 - t2) * 1000.0)
                t_xgb.append((t4 - t3) * 1000.0)
                t_atds.append((t5 - t4) * 1000.0)
                t_downstream.append((t5 - t2) * 1000.0)
                t_e2e.append((t5 - t0) * 1000.0)

    thermal_after = _read_pi_thermals()
    stage_stats = {
        "landmark_extraction": _latency_stats(t_lm),
        "feature_computation_21d": _latency_stats(t_feat),
        "gru_inference": _latency_stats(t_gru),
        "xgboost_inference": _latency_stats(t_xgb),
        "atds_alert_logic": _latency_stats(t_atds),
        "downstream_temporal_classifier_only": _latency_stats(t_downstream),
        "end_to_end_full_pipeline": _latency_stats(t_e2e),
    }

    def _model_size_kb(paths: list[Path]) -> float:
        return round(sum(p.stat().st_size for p in paths if p.exists()) / 1024.0, 2)

    x_seq = np.random.randn(1, 30, 21).astype(np.float32)
    g_seq = np.random.randn(1, 30, 22, 3).astype(np.float32)

    def _bench_callable(fn, size_kb: float, name: str) -> dict:
        for _ in range(warmup):
            fn()
        lat = []
        for _ in range(runs):
            a = time.perf_counter()
            fn()
            lat.append((time.perf_counter() - a) * 1000.0)
        st = _latency_stats(lat)
        e2e_mean = stage_stats["landmark_extraction"]["mean_ms"] + stage_stats["feature_computation_21d"]["mean_ms"] + st["mean_ms"]
        return {
            "Model": name,
            "Classifier_Mean_ms": st["mean_ms"],
            "Classifier_P95_ms": st["p95_ms"],
            "Classifier_P99_ms": st["p99_ms"],
            "Classifier_Only_FPS": st["fps_equivalent"],
            "EndToEnd_Mean_ms": round(e2e_mean, 3),
            "EndToEnd_FPS": round(1000.0 / e2e_mean, 2),
            "Model_Size_KB": size_kb,
        }

    def _run_proposed():
        with torch.no_grad():
            _, emb = gru_enc(torch.from_numpy(x_seq))
        _ = xgb_head.predict_proba(np.hstack([emb.numpy(), x_seq[:, -1, :], np.mean(x_seq, axis=1)]))
        _ = atds.step(0.5, 1.0)

    model_bench_rows = [
        _bench_callable(_run_proposed, _model_size_kb([models_dir / "proposed_gru_encoder.pt", models_dir / "proposed_xgb_head.json", models_dir / "scaler.pkl"]), "GRU+XGBoost (Proposed)"),
    ]

    optional_models = [
        ("Plain GRU", models_dir / "baseline_plain_gru.pt", lambda: GRUEncoder(21, 64, 2, 0.2), lambda m: m(torch.from_numpy(x_seq))),
        ("LSTM", models_dir / "baseline_lstm.pt", lambda: LSTMEncoder(21, 64, 2, 0.2), lambda m: m(torch.from_numpy(x_seq))),
        ("1D-TCN", models_dir / "baseline_1d_tcn.pt", lambda: TCNEncoder(21, 64, 0.2), lambda m: m(torch.from_numpy(x_seq))),
    ]
    for label, pth, ctor, runner in optional_models:
        if pth.is_file():
            mod = ctor()
            mod.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True)["model_state_dict"])
            mod.eval()
            model_bench_rows.append(_bench_callable(lambda m=mod, r=runner: r(m), _model_size_kb([pth]), label))

    stats_path = models_dir / "baseline_stats_xgb.json"
    if stats_path.is_file():
        stats_xgb = xgb.XGBClassifier()
        stats_xgb.load_model(str(stats_path))
        model_bench_rows.append(
            _bench_callable(
                lambda: stats_xgb.predict_proba(summarize_window_stats(x_seq)),
                _model_size_kb([stats_path, models_dir / "scaler.pkl"]),
                "XGBoost (Window Stats)",
            )
        )

    stgcn_path = models_dir / "baseline_st_gcn_22_node_graph.pt"
    if stgcn_path.is_file():
        stgcn_m = STGCNEncoder(3, 64, 22, 0.2)
        stgcn_m.load_state_dict(torch.load(stgcn_path, map_location="cpu", weights_only=True)["model_state_dict"])
        stgcn_m.eval()
        model_bench_rows.append(_bench_callable(lambda: stgcn_m(torch.from_numpy(g_seq)), _model_size_kb([stgcn_path]), "ST-GCN (22-Node Graph)"))

    trans_path = models_dir / "baseline_temporal_transformer.pt"
    if trans_path.is_file():
        trans_m = TemporalTransformerEncoder(21, 64, 4, 2, 128, 0.2)
        trans_m.load_state_dict(torch.load(trans_path, map_location="cpu", weights_only=True)["model_state_dict"])
        trans_m.eval()
        model_bench_rows.append(_bench_callable(lambda: trans_m(torch.from_numpy(x_seq)), _model_size_kb([trans_path]), "Temporal Transformer"))

    df_bench = pd.DataFrame(model_bench_rows)
    df_bench.to_csv(tables_dir / "efficiency_benchmark.csv", index=False)
    save_latex_table(
        df_bench,
        tables_dir / "efficiency_benchmark.tex",
        caption="CPU inference latency, classifier-only vs. true end-to-end FPS, and artifact size across evaluated architectures.",
        label="tab:efficiency",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    stages = ["landmark_extraction", "feature_computation_21d", "gru_inference", "xgboost_inference", "atds_alert_logic"]
    stage_labels = ["MediaPipe\nLandmarks", "21-Dim\nFeatures", "GRU\nInference", "XGBoost\nHead", "ATDS\nAlert"]
    vals = [stage_stats[s]["mean_ms"] for s in stages]
    ax1.bar(stage_labels, vals, color=["#4c72b0", "#55a868", "#c44e52", "#8172b3", "#ccb974"])
    ax1.set_ylabel("Mean Latency (ms)")
    ax1.set_title("Per-Stage Latency Breakdown (Proposed Pipeline)")
    for i, v in enumerate(vals):
        ax1.text(i, v + 0.3, f"{v:.2f} ms", ha="center", fontsize=8.5)

    ax2.barh(df_bench["Model"], df_bench["Classifier_Only_FPS"], color="#2b5c8f")
    ax2.set_xlabel("Classifier-Only Throughput (FPS)")
    ax2.set_title("Downstream Temporal Classifier FPS (CPU)")
    fig.tight_layout()
    fig.savefig(plots_dir / "latency_and_fps.png", dpi=300)
    fig.savefig(plots_dir / "latency_and_fps.pdf")
    plt.close(fig)

    report = {
        "system_metadata": get_system_metadata(num_threads=n_threads),
        "sample_frame_source": to_repo_relative(sample_source),
        "peak_rss_memory_mb": round(peak_rss_mb, 2),
        "thermals": {"before": thermal_before, "after": thermal_after},
        "warmup_runs": warmup,
        "timed_runs": runs,
        "stage_breakdown_ms": stage_stats,
        "throughput_summary": (
            "Downstream temporal sequence inference (GRU + XGBoost + ATDS on buffered 30x21 vectors) "
            f"achieves {stage_stats['downstream_temporal_classifier_only']['fps_equivalent']:.1f} FPS on CPU "
            f"({stage_stats['downstream_temporal_classifier_only']['mean_ms']:.3f} ms/frame), while full "
            "end-to-end camera-to-alert throughput including MediaPipe FaceLandmarker per-frame extraction is "
            f"{stage_stats['end_to_end_full_pipeline']['fps_equivalent']:.1f} FPS "
            f"({stage_stats['end_to_end_full_pipeline']['mean_ms']:.2f} ms/frame)."
        ),
    }
    save_json(report, metrics_dir / "efficiency_profile.json")
    print("=== STAGE 6: EFFICIENCY PROFILING COMPLETE ===")
    print(report["throughput_summary"])


if __name__ == "__main__":
    main()
