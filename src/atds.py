"""
Adaptive Temporal Drowsiness Score (ATDS) module.

Combines instantaneous model probabilities D_t with:
  1. Exponential smoothing:  D*_t = alpha * D_t + (1 - alpha) * D*_{t-1}
  2. Detection threshold:    D*_t >= threshold
  3. Sustained duration:     continuous exceedance >= sustained_seconds
  4. Alert cooldown:         minimum cooldown_seconds between successive alerts
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class ATDSOutput:
    raw_prob: float
    atds_score: float
    above_threshold: bool
    sustained_drowsy: bool
    alert_triggered: bool
    severity_level: int
    sustained_elapsed_sec: float


def severity_from_score(score: float) -> int:
    """Map ATDS score in [0, 1] to 4-tier severity level (0=Alert..3=Severe)."""
    if score >= 0.75:
        return 3
    if score >= 0.55:
        return 2
    if score >= 0.35:
        return 1
    return 0


class AdaptiveTemporalDrowsinessScore:
    """Stateful causal ATDS filter and alert hysteresis controller."""

    def __init__(
        self,
        alpha: float = 0.35,
        threshold: float = 0.60,
        sustained_seconds: float = 1.5,
        cooldown_seconds: float = 6.0,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        if sustained_seconds < 0.0:
            raise ValueError(f"sustained_seconds must be >= 0, got {sustained_seconds}")
        if cooldown_seconds < 0.0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown_seconds}")

        self.alpha = float(alpha)
        self.threshold = float(threshold)
        self.sustained_seconds = float(sustained_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.reset()

    def reset(self) -> None:
        """Reset smoothing memory and alert timers (e.g., at clip/session boundaries)."""
        self.d_star_prev: float = 0.0
        self.initialized: bool = False
        self.exceed_start_time: float | None = None
        self.last_alert_time: float | None = None

    def step(self, d_t: float, timestamp: float) -> ATDSOutput:
        """Advance ATDS by one causal step given probability `d_t` and `timestamp` (seconds)."""
        d_t = float(np.clip(d_t, 0.0, 1.0))
        if not self.initialized:
            # Start from neutral 0.0 prior per D*_t = alpha * D_t + (1 - alpha) * D*_{t-1}
            d_star = self.alpha * d_t
            self.initialized = True
        else:
            d_star = self.alpha * d_t + (1.0 - self.alpha) * self.d_star_prev
        self.d_star_prev = d_star

        above = d_star >= self.threshold
        sustained = False
        elapsed = 0.0

        if above:
            if self.exceed_start_time is None:
                self.exceed_start_time = timestamp
            elapsed = max(0.0, timestamp - self.exceed_start_time)
            if elapsed >= self.sustained_seconds:
                sustained = True
        else:
            self.exceed_start_time = None

        alert_triggered = False
        if sustained:
            if self.last_alert_time is None or (timestamp - self.last_alert_time) >= self.cooldown_seconds:
                alert_triggered = True
                self.last_alert_time = timestamp

        return ATDSOutput(
            raw_prob=d_t,
            atds_score=d_star,
            above_threshold=above,
            sustained_drowsy=sustained,
            alert_triggered=alert_triggered,
            severity_level=severity_from_score(d_star),
            sustained_elapsed_sec=elapsed,
        )


def apply_atds_to_stream(
    probs: np.ndarray,
    segment_ids: Iterable[int],
    timestamps: np.ndarray,
    alpha: float = 0.35,
    threshold: float = 0.60,
    sustained_seconds: float = 1.5,
    cooldown_seconds: float = 6.0,
) -> dict[str, np.ndarray]:
    """
    Run causal ATDS over ordered test windows, resetting cleanly between segments.
    Returns arrays: `atds_scores`, `sustained_preds`, `alert_triggers`.
    """
    atds = AdaptiveTemporalDrowsinessScore(
        alpha=alpha,
        threshold=threshold,
        sustained_seconds=sustained_seconds,
        cooldown_seconds=cooldown_seconds,
    )
    n = len(probs)
    scores = np.zeros(n, dtype=np.float32)
    preds = np.zeros(n, dtype=np.int64)
    alerts = np.zeros(n, dtype=np.int64)

    prev_seg = None
    for i, (p, seg, ts) in enumerate(zip(probs, segment_ids, timestamps)):
        if prev_seg is None or seg != prev_seg:
            atds.reset()
            prev_seg = seg
        out = atds.step(float(p), float(ts))
        scores[i] = out.atds_score
        preds[i] = 1 if out.sustained_drowsy else 0
        alerts[i] = 1 if out.alert_triggered else 0

    return {
        "atds_scores": scores,
        "sustained_preds": preds,
        "alert_triggers": alerts,
    }
