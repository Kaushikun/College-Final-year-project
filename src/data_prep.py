"""NTHU-DDD ingestion, temporal segmentation, contiguous ~900-frame sampling, and window generation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.leakage_check import run_leakage_audit
from src.utils import resolve_path, save_json, set_all_seeds, to_repo_relative


CLASS_TO_LABEL = {"notdrowsy": 0, "drowsy": 1}


def parse_nthu_filename(path: Path, class_dir_name: str) -> dict[str, Any]:
    """
    Parse NTHU-DDD filename `<subject>_<eyewear>_<behavior>_<frame_idx>_<label>.jpg`.
    """
    parts = path.stem.split("_")
    if len(parts) < 5:
        raise ValueError(f"Unexpected NTHU-DDD filename format: {path.name}")
    subject_id = parts[0]
    eyewear = parts[1]
    frame_idx = int(parts[-2])
    file_label_str = parts[-1]
    behavior = "_".join(parts[2:-2])
    if file_label_str != class_dir_name:
        raise ValueError(
            f"Folder/filename label mismatch for {path.name}: dir={class_dir_name}, file={file_label_str}"
        )
    return {
        "path": str(path),
        "filename": path.name,
        "subject_id": subject_id,
        "eyewear": eyewear,
        "behavior": behavior,
        "clip_id": f"{subject_id}_{eyewear}_{behavior}",
        "frame_idx": frame_idx,
        "label": CLASS_TO_LABEL[class_dir_name],
        "label_name": class_dir_name,
    }


def scan_nthu_ddd(dataset_root: Path) -> pd.DataFrame:
    """Scan NTHU-DDD folders and return a temporally sorted DataFrame."""
    records = []
    for class_name in ("notdrowsy", "drowsy"):
        class_dir = dataset_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing expected class directory: {class_dir}")
        for img_path in sorted(class_dir.glob("*.jpg")):
            records.append(parse_nthu_filename(img_path, class_name))
    df = pd.DataFrame(records)
    df = df.sort_values(["subject_id", "clip_id", "frame_idx"]).reset_index(drop=True)
    return df


def assign_contiguous_segments(df: pd.DataFrame, max_frame_gap: int = 15) -> pd.DataFrame:
    """
    Assign `segment_id` per contiguous same-label run inside each clip.
    Starts a new segment whenever subject, clip, or label changes, or frame gap > max_frame_gap.
    """
    df = df.sort_values(["subject_id", "clip_id", "frame_idx"]).reset_index(drop=True)
    segment_ids = np.zeros(len(df), dtype=np.int32)
    seg_counter = 0

    prev_clip = None
    prev_label = None
    prev_fidx = None

    for i, row in enumerate(df.itertuples(index=False)):
        new_seg = (
            prev_clip is None
            or row.clip_id != prev_clip
            or row.label != prev_label
            or (row.frame_idx - prev_fidx) > max_frame_gap
        )
        if new_seg:
            seg_counter += 1
        segment_ids[i] = seg_counter
        prev_clip = row.clip_id
        prev_label = row.label
        prev_fidx = row.frame_idx

    df["segment_id"] = segment_ids
    seg_lengths = df.groupby("segment_id")["frame_idx"].transform("count")
    df["segment_length"] = seg_lengths
    return df


def sample_contiguous_budget_runs(
    df_train: pd.DataFrame,
    target_frames: int = 900,
    min_run_length: int = 45,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Sample ~target_frames from training subjects as balanced contiguous same-label runs.
    Each sampled run has length >= min_run_length so W=15, 30, 45 windows can all be constructed.
    """
    rng = np.random.default_rng(seed)
    eligible = df_train[df_train["segment_length"] >= min_run_length].copy()
    seg_meta = (
        eligible.groupby("segment_id")
        .agg(
            subject_id=("subject_id", "first"),
            label=("label", "first"),
            eyewear=("eyewear", "first"),
            behavior=("behavior", "first"),
            length=("frame_idx", "count"),
        )
        .reset_index()
    )

    # Group segments by (subject_id, label, eyewear) for balanced round-robin selection
    strata = {}
    for key, grp in seg_meta.groupby(["subject_id", "label", "eyewear"]):
        ids = grp["segment_id"].tolist()
        rng.shuffle(ids)
        strata[key] = ids

    # Aim for ~56 frames per selected run (~16 runs -> ~896 frames)
    run_slice_len = max(min_run_length, 56)
    max_runs = max(1, round(target_frames / run_slice_len))

    selected_segments: list[tuple[int, int]] = []
    strata_keys = sorted(strata.keys())
    idx_in_stratum = {k: 0 for k in strata_keys}
    used_frames = 0

    while len(selected_segments) < max_runs and used_frames < target_frames:
        progressed = False
        for k in strata_keys:
            if len(selected_segments) >= max_runs or used_frames >= target_frames:
                break
            pos = idx_in_stratum[k]
            if pos < len(strata[k]):
                seg_id = strata[k][pos]
                idx_in_stratum[k] += 1
                seg_len = int(seg_meta.loc[seg_meta["segment_id"] == seg_id, "length"].iloc[0])
                take_len = min(seg_len, run_slice_len)
                selected_segments.append((seg_id, take_len))
                used_frames += take_len
                progressed = True
        if not progressed:
            break

    # Extract contiguous slice (centered or random offset within segment) for each chosen segment
    chosen_frames = []
    for seg_id, take_len in selected_segments:
        seg_df = eligible[eligible["segment_id"] == seg_id].sort_values("frame_idx")
        max_start = len(seg_df) - take_len
        start_offset = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        chosen_frames.append(seg_df.iloc[start_offset : start_offset + take_len])

    budget_df = pd.concat(chosen_frames, ignore_index=True)
    budget_df = budget_df.sort_values(["subject_id", "clip_id", "frame_idx"]).reset_index(drop=True)
    return budget_df


def build_window_metadata(
    df_split: pd.DataFrame,
    window_length: int,
    stride: int,
) -> list[dict[str, Any]]:
    """Construct sliding window metadata dicts strictly inside contiguous segments."""
    windows: list[dict[str, Any]] = []
    for seg_id, seg_df in df_split.groupby("segment_id", sort=True):
        seg_df = seg_df.sort_values("frame_idx").reset_index(drop=True)
        n = len(seg_df)
        if n < window_length:
            continue
        for start in range(0, n - window_length + 1, stride):
            win = seg_df.iloc[start : start + window_length]
            windows.append(
                {
                    "segment_id": int(seg_id),
                    "subject_id": str(win["subject_id"].iloc[0]),
                    "clip_id": str(win["clip_id"].iloc[0]),
                    "eyewear": str(win["eyewear"].iloc[0]),
                    "behavior": str(win["behavior"].iloc[0]),
                    "label": int(win["label"].iloc[0]),
                    "subjects": win["subject_id"].tolist(),
                    "clip_ids": win["clip_id"].tolist(),
                    "frame_labels": win["label"].tolist(),
                    "frame_indices": win["frame_idx"].tolist(),
                    "paths": win["path"].tolist(),
                }
            )
    return windows


def prepare_all_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full Stage 1 data preparation, splitting, budget sampling, and leakage audit."""
    seed = int(cfg["project"]["primary_seed"])
    set_all_seeds(seed)

    env_root = os.environ.get("NTHU_DDD_ROOT")
    if env_root:
        dataset_root = Path(env_root)
    else:
        dataset_root = resolve_path(cfg["paths"]["nthu_ddd_root"])
        if not dataset_root.is_dir():
            kaggle_fallback = Path.home() / ".cache" / "kagglehub" / "datasets" / "ikhlaselhamly" / "nthu-ddd" / "versions" / "1" / "NTHU-DDD"
            if kaggle_fallback.is_dir():
                dataset_root = kaggle_fallback
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    splits_dir = resolve_path(cfg["paths"]["results_dir"]) / "splits"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    df = scan_nthu_ddd(dataset_root)
    max_gap = int(cfg["data_prep"]["max_frame_gap"])
    df = assign_contiguous_segments(df, max_frame_gap=max_gap)

    split_cfg = cfg["data_prep"]["split"]
    subject_to_split = {}
    for s in split_cfg["train_subjects"]:
        subject_to_split[str(s)] = "train"
    for s in split_cfg["val_subjects"]:
        subject_to_split[str(s)] = "val"
    for s in split_cfg["test_subjects"]:
        subject_to_split[str(s)] = "test"

    df["split"] = df["subject_id"].map(subject_to_split)
    if df["split"].isna().any():
        missing = sorted(df.loc[df["split"].isna(), "subject_id"].unique())
        raise ValueError(f"Unassigned subjects found: {missing}")

    # Full manifest (all 18,000 frames)
    df.to_csv(manifests_dir / "nthu_full_frames.csv", index=False)

    # Budget manifest: ~900 training frames (contiguous runs), full val & test frames
    df_train_budget = sample_contiguous_budget_runs(
        df[df["split"] == "train"],
        target_frames=int(cfg["data_prep"]["train_budget_frames"]),
        min_run_length=int(cfg["data_prep"]["min_run_length"]),
        seed=seed,
    )
    df_val = df[df["split"] == "val"].copy()
    df_test = df[df["split"] == "test"].copy()
    df_budget = pd.concat([df_train_budget, df_val, df_test], ignore_index=True)
    df_budget.to_csv(manifests_dir / "nthu_budget900_frames.csv", index=False)

    # Generate window audits for W in [15, 30, 45]
    window_summary = {}
    all_windows_default = []
    default_w = int(cfg["data_prep"]["default_window_length"])
    stride_tr = int(cfg["data_prep"]["stride_train"])
    stride_ev = int(cfg["data_prep"]["stride_eval"])

    for w_len in cfg["data_prep"]["window_lengths"]:
        w_len = int(w_len)
        w_tr = build_window_metadata(df_train_budget, w_len, stride_tr)
        w_val = build_window_metadata(df_val, w_len, stride_ev)
        w_test = build_window_metadata(df_test, w_len, stride_ev)
        window_summary[str(w_len)] = {
            "train_windows": len(w_tr),
            "train_drowsy": sum(x["label"] == 1 for x in w_tr),
            "train_notdrowsy": sum(x["label"] == 0 for x in w_tr),
            "val_windows": len(w_val),
            "test_windows": len(w_test),
        }
        if w_len == default_w:
            all_windows_default = w_tr + w_val + w_test

    # Run automated leakage audit on default W=30 windows + budget frames
    leakage_report = run_leakage_audit(df_budget, all_windows_default, max_frame_gap=max_gap)
    save_json(leakage_report.to_dict(), splits_dir / "leakage_check.json")
    if not leakage_report.passed:
        raise RuntimeError(f"Leakage check FAILED: {leakage_report.violations}")

    # 4-fold Leave-One-Subject-Out (LOSO) definition across all 4 subjects
    all_subjects = sorted(df["subject_id"].unique().tolist())
    loso_folds = []
    for idx, test_s in enumerate(all_subjects):
        remaining = [s for s in all_subjects if s != test_s]
        val_s = remaining[(idx) % len(remaining)]
        train_s = [s for s in remaining if s != val_s]
        loso_folds.append(
            {
                "fold": idx + 1,
                "train_subjects": train_s,
                "val_subjects": [val_s],
                "test_subjects": [test_s],
            }
        )
    save_json({"dataset": "NTHU-DDD (ikhlaselhamly/nthu-ddd)", "folds": loso_folds}, splits_dir / "loso_splits.json")

    split_summary = {
        "dataset_root": to_repo_relative(dataset_root),
        "total_subjects_in_dataset": len(all_subjects),
        "all_subjects": all_subjects,
        "split_justification": (
            "ikhlaselhamly/nthu-ddd contains 4 distinct subjects (001, 002, 005, 006), whereas the original "
            "22/8/7 split (37 subjects) belonged to the MRL Eye Dataset for eye-state CNN pretraining. "
            "For NTHU-DDD we assign 2 subjects to train (001, 002), 1 to val (006), and 1 to test (005, which "
            "contains both glasses and noglasses and all 4 behaviors), supplemented by 4-fold LOSO cross-validation."
        ),
        "train_subjects": split_cfg["train_subjects"],
        "val_subjects": split_cfg["val_subjects"],
        "test_subjects": split_cfg["test_subjects"],
        "train_budget_frames_count": int(len(df_train_budget)),
        "train_budget_runs_count": int(df_train_budget["segment_id"].nunique()),
        "train_budget_class_counts": df_train_budget["label_name"].value_counts().to_dict(),
        "train_budget_eyewear_counts": df_train_budget["eyewear"].value_counts().to_dict(),
        "train_full_frames_count": int((df["split"] == "train").sum()),
        "val_frames_count": int(len(df_val)),
        "test_frames_count": int(len(df_test)),
        "window_summary_budget900": window_summary,
    }
    save_json(split_summary, splits_dir / "subject_split.json")
    return {"split_summary": split_summary, "leakage_report": leakage_report.to_dict()}
