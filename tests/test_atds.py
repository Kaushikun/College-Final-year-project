"""Unit tests for ATDS smoothing, threshold, sustained duration, and cooldown."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.atds import AdaptiveTemporalDrowsinessScore, apply_atds_to_stream


def test_atds_exponential_smoothing_and_sustained_alert():
    atds = AdaptiveTemporalDrowsinessScore(
        alpha=0.5, threshold=0.60, sustained_seconds=1.0, cooldown_seconds=5.0
    )
    # t=0.0: D*_0 = 0.5 * 0.9 = 0.45 < 0.60
    o0 = atds.step(0.9, 0.0)
    assert np.isclose(o0.atds_score, 0.45)
    assert not o0.above_threshold
    assert not o0.sustained_drowsy

    # t=0.5: D*_1 = 0.5 * 0.9 + 0.5 * 0.45 = 0.675 >= 0.60 (onset)
    o1 = atds.step(0.9, 0.5)
    assert o1.above_threshold
    assert not o1.sustained_drowsy  # elapsed 0.0 < 1.0

    # t=1.6: elapsed = 1.1 >= 1.0 -> sustained + alert triggered
    o2 = atds.step(0.9, 1.6)
    assert o2.sustained_drowsy
    assert o2.alert_triggered

    # t=3.0: still drowsy, but within 5.0s cooldown -> sustained True, alert_triggered False
    o3 = atds.step(0.9, 3.0)
    assert o3.sustained_drowsy
    assert not o3.alert_triggered

    # t=7.0: cooldown (7.0 - 1.6 = 5.4 >= 5.0) expired -> alert_triggered True
    o4 = atds.step(0.9, 7.0)
    assert o4.alert_triggered


def test_atds_stream_resets_across_segments():
    probs = np.array([0.95, 0.95, 0.1, 0.1], dtype=np.float32)
    segs = [1, 1, 2, 2]
    ts = np.array([0.0, 2.0, 0.0, 1.0])
    out = apply_atds_to_stream(probs, segs, ts, alpha=0.5, threshold=0.40, sustained_seconds=1.0, cooldown_seconds=5.0)
    assert out["atds_scores"][2] < 0.1  # Reset at segment 2 boundary
    assert out["sustained_preds"][1] == 1
    assert out["sustained_preds"][2] == 0
