"""Stage 2 CLI: Extract 21-dim features and 22-node landmark graphs across NTHU-DDD."""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import FEATURE_NAMES_21, TemporalFeatureState
from src.landmarks import GRAPH_LANDMARK_INDICES, MediaPipeLandmarkExtractor
from src.utils import load_config, resolve_path, save_json, to_repo_relative


def _process_clip_chunk(args_tuple):
    """Worker function to extract landmarks & 21-dim features for a list of clips."""
    rows_records, task_path, nominal_fps, feat_cfg = args_tuple
    n = len(rows_records)
    feats = np.zeros((n, len(FEATURE_NAMES_21)), dtype=np.float32)
    graphs = np.zeros((n, len(GRAPH_LANDMARK_INDICES), 3), dtype=np.float32)
    detected = np.zeros(n, dtype=np.uint8)

    state = TemporalFeatureState(
        ear_threshold=float(feat_cfg["ear_threshold"]),
        mar_threshold=float(feat_cfg["mar_threshold"]),
        ear_consec_frames=int(feat_cfg["ear_consec_frames"]),
        perclos_window_sec=float(feat_cfg["perclos_window_sec"]),
        rolling_window_frames=int(feat_cfg["rolling_window_frames"]),
        max_missing_streak=int(feat_cfg["max_missing_streak"]),
    )

    prev_clip = None
    prev_seg = None
    with MediaPipeLandmarkExtractor(model_asset_path=task_path) as extractor:
        backend_name = extractor.backend
        for i, row in enumerate(rows_records):
            if row["clip_id"] != prev_clip or row["segment_id"] != prev_seg:
                state.reset()
                prev_clip = row["clip_id"]
                prev_seg = row["segment_id"]

            frame = cv2.imread(row["path"])
            if frame is None:
                lms = None
                h, w = 480, 640
            else:
                h, w = frame.shape[:2]
                lms = extractor.extract(frame)

            timestamp = float(row["frame_idx"]) / nominal_fps
            vec, g_nodes, ok = state.step(lms, w, h, timestamp)
            feats[i] = vec
            graphs[i] = g_nodes
            detected[i] = 1 if ok else 0

    return feats, graphs, detected, backend_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 21-dim facial landmark features from NTHU-DDD.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--limit", type=int, default=0, help="Optional frame limit for quick smoke tests.")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker processes.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    features_dir = resolve_path(cfg["paths"]["features_dir"])
    metrics_dir = resolve_path(cfg["paths"]["results_dir"]) / "metrics"
    features_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifests_dir / "nthu_full_frames.csv", dtype={"subject_id": str})
    df["subject_id"] = df["subject_id"].str.zfill(3)
    if args.limit > 0:
        df = df.iloc[: args.limit].copy()

    nominal_fps = float(cfg["data_prep"]["nominal_fps"])
    feat_cfg = cfg["features"]
    task_path = cfg["paths"]["face_landmarker_task"]

    n_total = len(df)
    workers = 1 if args.limit > 0 else max(1, min(args.workers, os.cpu_count() or 1))
    t0 = time.perf_counter()

    # Partition dataframe by clip_id into balanced worker chunks without splitting any clip
    clip_groups = [grp.to_dict("records") for _, grp in df.groupby("clip_id", sort=True)]
    chunks: list[list[dict]] = [[] for _ in range(min(workers, len(clip_groups)))]
    # Greedy load-balancing by frame count
    chunk_sizes = [0] * len(chunks)
    for grp_recs in sorted(clip_groups, key=len, reverse=True):
        idx = int(np.argmin(chunk_sizes))
        chunks[idx].extend(grp_recs)
        chunk_sizes[idx] += len(grp_recs)

    print(f"Extracting {n_total} frames across {len(chunks)} worker(s)...", flush=True)
    if len(chunks) == 1:
        res_list = [_process_clip_chunk((chunks[0], task_path, nominal_fps, feat_cfg))]
    else:
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            payloads = [(c, task_path, nominal_fps, feat_cfg) for c in chunks]
            res_list = list(ex.map(_process_clip_chunk, payloads))

    # Reassemble in exact chunk order -> rebuild dataframe matching processed rows
    all_records = [rec for c in chunks for rec in c]
    df_proc = pd.DataFrame(all_records)
    features_mat = np.vstack([r[0] for r in res_list])
    graph_mat = np.vstack([r[1] for r in res_list])
    face_detected_arr = np.concatenate([r[2] for r in res_list])
    backend_name = res_list[0][3]

    # Re-sort consistently by subject_id, clip_id, frame_idx
    sort_idx = np.lexsort(
        (df_proc["frame_idx"].to_numpy(), df_proc["clip_id"].astype(str).to_numpy(), df_proc["subject_id"].astype(str).to_numpy())
    )
    df_proc = df_proc.iloc[sort_idx].reset_index(drop=True)
    features_mat = features_mat[sort_idx]
    graph_mat = graph_mat[sort_idx]
    face_detected_arr = face_detected_arr[sort_idx]

    df_out = df_proc.copy()
    df_out["face_detected"] = face_detected_arr
    for j, fname in enumerate(FEATURE_NAMES_21):
        df_out[fname] = features_mat[:, j]

    csv_path = features_dir / "nthu_all_features.csv"
    npz_path = features_dir / "nthu_all_features.npz"
    df_out.to_csv(csv_path, index=False)
    np.savez_compressed(
        npz_path,
        features=features_mat,
        graph_nodes=graph_mat,
        face_detected=face_detected_arr,
        feature_names=np.asarray(FEATURE_NAMES_21, dtype=str),
        subject_ids=np.asarray(df_proc["subject_id"].astype(str).tolist(), dtype=str),
        clip_ids=np.asarray(df_proc["clip_id"].astype(str).tolist(), dtype=str),
        segment_ids=df_proc["segment_id"].to_numpy(dtype=np.int32),
        frame_indices=df_proc["frame_idx"].to_numpy(dtype=np.int32),
        labels=df_proc["label"].to_numpy(dtype=np.int32),
        eyewear=np.asarray(df_proc["eyewear"].astype(str).tolist(), dtype=str),
        behavior=np.asarray(df_proc["behavior"].astype(str).tolist(), dtype=str),
        paths=np.asarray(df_proc["path"].astype(str).tolist(), dtype=str),
    )

    fail_rate_overall = float(1.0 - face_detected_arr.mean())
    by_subject = {
        str(k): round(float(1.0 - g["face_detected"].mean()), 5)
        for k, g in df_out.groupby("subject_id")
    }
    by_eyewear = {
        str(k): round(float(1.0 - g["face_detected"].mean()), 5)
        for k, g in df_out.groupby("eyewear")
    }
    by_behavior = {
        str(k): round(float(1.0 - g["face_detected"].mean()), 5)
        for k, g in df_out.groupby("behavior")
    }

    report = {
        "backend": backend_name,
        "workers": len(chunks),
        "total_frames": int(n_total),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "no_face_policy": feat_cfg["no_face_policy"],
        "max_missing_streak": int(feat_cfg["max_missing_streak"]),
        "overall_detection_success_rate": round(float(face_detected_arr.mean()), 5),
        "overall_detection_failure_rate": round(fail_rate_overall, 5),
        "failure_rate_by_subject": by_subject,
        "failure_rate_by_eyewear": by_eyewear,
        "failure_rate_by_behavior": by_behavior,
        "csv_path": to_repo_relative(csv_path),
        "npz_path": to_repo_relative(npz_path),
    }
    save_json(report, metrics_dir / "feature_extraction_report.json")
    print("=== STAGE 2: FEATURE EXTRACTION COMPLETE ===")
    print(f"Elapsed: {report['elapsed_sec']}s | Detection rate: {(1.0 - fail_rate_overall) * 100:.2f}% (fail={fail_rate_overall * 100:.2f}%)")
    print(f"By subject failure: {by_subject}")
    print(f"By eyewear failure: {by_eyewear}")


if __name__ == "__main__":
    main()
