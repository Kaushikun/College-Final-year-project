"""Automated subject-disjoint and temporal-window data leakage checker."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import pandas as pd


@dataclass
class LeakageReport:
    passed: bool
    subject_disjoint_ok: bool
    path_disjoint_ok: bool
    window_subject_purity_ok: bool
    window_clip_purity_ok: bool
    window_label_purity_ok: bool
    window_temporal_order_ok: bool
    window_gap_ok: bool
    train_subjects: list[str]
    val_subjects: list[str]
    test_subjects: list[str]
    overlapping_subjects: list[str]
    overlapping_paths_count: int
    total_windows_checked: int
    violations: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def verify_frame_splits(df_frames: pd.DataFrame) -> tuple[bool, list[str], dict]:
    """Verify no subject or image path appears in more than one split."""
    violations: list[str] = []
    splits = {}
    paths = {}
    for split_name in ("train", "val", "test"):
        sub = df_frames[df_frames["split"] == split_name]
        splits[split_name] = set(sub["subject_id"].astype(str).unique())
        paths[split_name] = set(sub["path"].astype(str).unique())

    overlaps = (
        (splits["train"] & splits["val"])
        | (splits["train"] & splits["test"])
        | (splits["val"] & splits["test"])
    )
    if overlaps:
        violations.append(f"Subject overlap across splits: {sorted(overlaps)}")

    path_overlaps = (
        (paths["train"] & paths["val"])
        | (paths["train"] & paths["test"])
        | (paths["val"] & paths["test"])
    )
    if path_overlaps:
        violations.append(f"Image path overlap across splits: {len(path_overlaps)} duplicate paths")

    meta = {
        "train_subjects": sorted(splits["train"]),
        "val_subjects": sorted(splits["val"]),
        "test_subjects": sorted(splits["test"]),
        "overlapping_subjects": sorted(overlaps),
        "overlapping_paths_count": len(path_overlaps),
    }
    return len(violations) == 0, violations, meta


def verify_window_records(
    windows: Iterable[dict],
    max_frame_gap: int = 15,
) -> tuple[bool, dict[str, bool], int, list[str]]:
    """
    Verify every sliding window:
      - belongs to exactly one subject,
      - belongs to exactly one clip_id,
      - has uniform frame-level label (no label boundary crossing),
      - has strictly increasing frame indices with gap <= max_frame_gap.
    """
    violations: list[str] = []
    subj_ok = True
    clip_ok = True
    lbl_ok = True
    order_ok = True
    gap_ok = True
    count = 0

    for idx, win in enumerate(windows):
        count += 1
        subjs = set(map(str, win["subjects"]))
        clips = set(map(str, win["clip_ids"]))
        labels = set(map(int, win["frame_labels"]))
        fidxs = [int(x) for x in win["frame_indices"]]

        if len(subjs) != 1:
            subj_ok = False
            violations.append(f"Window {idx} crosses subjects: {sorted(subjs)}")
        if len(clips) != 1:
            clip_ok = False
            violations.append(f"Window {idx} crosses clips: {sorted(clips)}")
        if len(labels) != 1:
            lbl_ok = False
            violations.append(f"Window {idx} crosses label boundary: {sorted(labels)}")
        if any(b <= a for a, b in zip(fidxs, fidxs[1:])):
            order_ok = False
            violations.append(f"Window {idx} frame indices not strictly increasing")
        if any((b - a) > max_frame_gap for a, b in zip(fidxs, fidxs[1:])):
            gap_ok = False
            violations.append(f"Window {idx} exceeds max_frame_gap={max_frame_gap}")

        if len(violations) >= 25:
            break

    flags = {
        "window_subject_purity_ok": subj_ok,
        "window_clip_purity_ok": clip_ok,
        "window_label_purity_ok": lbl_ok,
        "window_temporal_order_ok": order_ok,
        "window_gap_ok": gap_ok,
    }
    return all(flags.values()), flags, count, violations


def run_leakage_audit(
    df_frames: pd.DataFrame,
    windows: Iterable[dict],
    max_frame_gap: int = 15,
) -> LeakageReport:
    """Run full frame-level and window-level leakage verification."""
    frame_ok, frame_violations, meta = verify_frame_splits(df_frames)
    win_ok, win_flags, win_count, win_violations = verify_window_records(
        windows, max_frame_gap=max_frame_gap
    )
    all_violations = frame_violations + win_violations
    passed = frame_ok and win_ok and (win_count > 0)
    if win_count == 0:
        all_violations.append("Zero windows found to verify.")

    return LeakageReport(
        passed=passed,
        subject_disjoint_ok=(len(meta["overlapping_subjects"]) == 0),
        path_disjoint_ok=(meta["overlapping_paths_count"] == 0),
        window_subject_purity_ok=win_flags["window_subject_purity_ok"],
        window_clip_purity_ok=win_flags["window_clip_purity_ok"],
        window_label_purity_ok=win_flags["window_label_purity_ok"],
        window_temporal_order_ok=win_flags["window_temporal_order_ok"],
        window_gap_ok=win_flags["window_gap_ok"],
        train_subjects=meta["train_subjects"],
        val_subjects=meta["val_subjects"],
        test_subjects=meta["test_subjects"],
        overlapping_subjects=meta["overlapping_subjects"],
        overlapping_paths_count=meta["overlapping_paths_count"],
        total_windows_checked=win_count,
        violations=all_violations,
    )
