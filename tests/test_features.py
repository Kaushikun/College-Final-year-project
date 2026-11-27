"""Unit tests for the 21-dimensional feature math and no-face fallback policy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import FEATURE_NAMES_21, TemporalFeatureState, compute_ear, compute_mar
from src.landmarks import HEAD_POSE_IDX, LEFT_EYE_IDX, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, RIGHT_EYE_IDX


def _make_synthetic_landmarks(ear_ratio: float = 0.30, mar_ratio: float = 0.20) -> np.ndarray:
    lms = np.full((468, 3), 0.5, dtype=np.float32)
    # Eyes width = 0.10 in normalized coords -> height = width * ear_ratio
    for cx, idxs in [(0.35, LEFT_EYE_IDX), (0.65, RIGHT_EYE_IDX)]:
        w = 0.10
        h = w * ear_ratio
        pts = [
            (cx - w / 2, 0.40),
            (cx - w / 4, 0.40 - h / 2),
            (cx + w / 4, 0.40 - h / 2),
            (cx + w / 2, 0.40),
            (cx + w / 4, 0.40 + h / 2),
            (cx - w / 4, 0.40 + h / 2),
        ]
        for idx, (x, y) in zip(idxs, pts):
            lms[idx] = (x, y, 0.0)

    # Mouth width = 0.12 -> height = width * mar_ratio
    mw = 0.12
    mh = mw * mar_ratio
    lms[MOUTH_LEFT] = (0.50 - mw / 2, 0.70, 0.0)
    lms[MOUTH_RIGHT] = (0.50 + mw / 2, 0.70, 0.0)
    lms[MOUTH_TOP] = (0.50, 0.70 - mh / 2, 0.0)
    lms[MOUTH_BOTTOM] = (0.50, 0.70 + mh / 2, 0.0)

    lms[HEAD_POSE_IDX["nose_tip"]] = (0.50, 0.52, -0.05)
    lms[HEAD_POSE_IDX["chin"]] = (0.50, 0.85, 0.02)
    lms[HEAD_POSE_IDX["left_eye_corner"]] = (0.30, 0.40, 0.04)
    lms[HEAD_POSE_IDX["right_eye_corner"]] = (0.70, 0.40, 0.04)
    lms[HEAD_POSE_IDX["left_mouth_corner"]] = (0.42, 0.70, 0.02)
    lms[HEAD_POSE_IDX["right_mouth_corner"]] = (0.58, 0.70, 0.02)
    return lms


def test_ear_and_mar_formulas():
    lms = _make_synthetic_landmarks(ear_ratio=0.32, mar_ratio=0.65)
    coords = lms[:, :2] * np.array([640.0, 480.0], dtype=np.float32)
    # Note: image aspect 640x480 stretches x by 4/3 vs y, so compute on square 500x500
    coords_sq = lms[:, :2] * np.array([500.0, 500.0], dtype=np.float32)
    ear_l = compute_ear(coords_sq[LEFT_EYE_IDX])
    mar = compute_mar(coords_sq)
    assert np.isclose(ear_l, 0.32, atol=1e-4)
    assert np.isclose(mar, 0.65, atol=1e-4)
    assert coords.shape == (468, 2)


def test_21_dim_vector_and_no_face_policy():
    state = TemporalFeatureState(max_missing_streak=2)
    lms_open = _make_synthetic_landmarks(ear_ratio=0.32, mar_ratio=0.20)
    lms_closed = _make_synthetic_landmarks(ear_ratio=0.10, mar_ratio=0.70)

    v1, g1, ok1 = state.step(lms_open, 500, 500, timestamp=0.0)
    assert len(v1) == len(FEATURE_NAMES_21) == 21
    assert g1.shape == (22, 3)
    assert ok1 is True
    assert v1[8] == 0.0  # yawn_indicator off

    v2, _, ok2 = state.step(lms_closed, 500, 500, timestamp=0.1)
    assert ok2 is True
    assert v2[8] == 1.0  # yawn_indicator on (MAR=0.70 > 0.60)
    assert v2[6] < 0.0   # ear_velocity negative

    # First missed detection -> carry forward spatial state, zero velocities
    v3, _, ok3 = state.step(None, 500, 500, timestamp=0.2)
    assert ok3 is False
    assert np.isclose(v3[2], v2[2], atol=1e-5)
    assert v3[6] == 0.0 and v3[16] == 0.0

    # Exceed max_missing_streak=2 -> reset to neutral baseline
    _ = state.step(None, 500, 500, timestamp=0.3)
    v5, _, ok5 = state.step(None, 500, 500, timestamp=0.4)
    assert ok5 is False
    assert np.isclose(v5[2], 0.30, atol=1e-5)
