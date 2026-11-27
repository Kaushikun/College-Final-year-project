"""Unit tests for subject-disjoint and window-boundary leakage checks."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.leakage_check import run_leakage_audit


def _make_clean_df():
    return pd.DataFrame(
        [
            {"path": "a1.jpg", "subject_id": "001", "split": "train"},
            {"path": "a2.jpg", "subject_id": "001", "split": "train"},
            {"path": "b1.jpg", "subject_id": "006", "split": "val"},
            {"path": "c1.jpg", "subject_id": "005", "split": "test"},
        ]
    )


def _make_clean_window():
    return {
        "subjects": ["001", "001", "001"],
        "clip_ids": ["001_glasses_yawning", "001_glasses_yawning", "001_glasses_yawning"],
        "frame_labels": [1, 1, 1],
        "frame_indices": [10, 12, 15],
    }


def test_clean_split_and_windows_pass():
    report = run_leakage_audit(_make_clean_df(), [_make_clean_window()], max_frame_gap=15)
    assert report.passed is True
    assert report.violations == []


def test_subject_overlap_detected():
    df = _make_clean_df()
    df.loc[2, "subject_id"] = "001"  # 001 in both train and val
    report = run_leakage_audit(df, [_make_clean_window()], max_frame_gap=15)
    assert report.passed is False
    assert report.subject_disjoint_ok is False


def test_window_cross_label_detected():
    win = _make_clean_window()
    win["frame_labels"] = [0, 0, 1]
    report = run_leakage_audit(_make_clean_df(), [win], max_frame_gap=15)
    assert report.passed is False
    assert report.window_label_purity_ok is False


def test_window_cross_subject_detected():
    win = _make_clean_window()
    win["subjects"] = ["001", "001", "002"]
    report = run_leakage_audit(_make_clean_df(), [win], max_frame_gap=15)
    assert report.passed is False
    assert report.window_subject_purity_ok is False


def test_window_large_gap_detected():
    win = _make_clean_window()
    win["frame_indices"] = [10, 12, 50]
    report = run_leakage_audit(_make_clean_df(), [win], max_frame_gap=15)
    assert report.passed is False
    assert report.window_gap_ok is False
