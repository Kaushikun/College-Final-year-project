"""Shared real-time CPU inference engine for webcam and video-file demos."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import torch
import xgboost as xgb

from src.atds import AdaptiveTemporalDrowsinessScore
from src.features import TemporalFeatureState
from src.landmarks import MediaPipeLandmarkExtractor
from src.models.sequence_models import GRUEncoder
from src.utils import load_config, resolve_path


class RealtimeDrowsinessRunner:
    """Real-time frame-by-frame MediaPipe -> 21-dim -> 2-layer GRU -> XGBoost -> ATDS runner."""

    def __init__(self, config_path: str | Path | None = None, models_dir: str | Path | None = None):
        self.cfg = load_config(config_path)
        torch.set_num_threads(int(self.cfg["project"]["num_threads"]))
        mdir = Path(models_dir) if models_dir else (resolve_path(self.cfg["paths"]["results_dir"]) / "models")

        self.scaler = joblib.load(mdir / "scaler.pkl")
        ckpt = torch.load(mdir / "proposed_gru_encoder.pt", map_location="cpu", weights_only=True)
        self.gru = GRUEncoder(ckpt["input_dim"], ckpt["hidden_dim"], ckpt["num_layers"], ckpt["dropout"])
        self.gru.load_state_dict(ckpt["model_state_dict"])
        self.gru.eval()

        self.xgb = xgb.XGBClassifier()
        self.xgb.load_model(str(mdir / "proposed_xgb_head.json"))

        self.extractor = MediaPipeLandmarkExtractor(model_asset_path=self.cfg["paths"]["face_landmarker_task"])
        fcfg = self.cfg["features"]
        self.feat_state = TemporalFeatureState(
            ear_threshold=float(fcfg["ear_threshold"]),
            mar_threshold=float(fcfg["mar_threshold"]),
            ear_consec_frames=int(fcfg["ear_consec_frames"]),
            perclos_window_sec=float(fcfg["perclos_window_sec"]),
            rolling_window_frames=int(fcfg["rolling_window_frames"]),
            max_missing_streak=int(fcfg["max_missing_streak"]),
        )
        acfg = self.cfg["atds"]
        self.atds = AdaptiveTemporalDrowsinessScore(
            alpha=float(acfg["alpha"]),
            threshold=float(acfg["threshold"]),
            sustained_seconds=float(acfg["sustained_seconds"]),
            cooldown_seconds=float(acfg["cooldown_seconds"]),
        )
        self.window_len = int(self.cfg["data_prep"]["default_window_length"])
        self.buffer: deque[np.ndarray] = deque(maxlen=self.window_len)
        self.fps_hist: deque[float] = deque(maxlen=30)

    def process_frame(self, frame: np.ndarray, timestamp: float | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        ts = timestamp if timestamp is not None else t0
        h, w = frame.shape[:2]

        lms = self.extractor.extract(frame)
        vec, _, face_ok = self.feat_state.step(lms, w, h, ts)
        vec_norm = self.scaler.transform(vec.reshape(1, -1))[0].astype(np.float32)
        self.buffer.append(vec_norm)

        if len(self.buffer) < self.window_len:
            prob = 0.0
            atds_out = self.atds.step(prob, ts)
            state_str = f"WARMING UP ({len(self.buffer)}/{self.window_len})"
        else:
            seq = np.asarray(self.buffer, dtype=np.float32)[None, :, :]
            with torch.no_grad():
                _, emb = self.gru(torch.from_numpy(seq))
            hybrid = np.hstack([emb.numpy(), seq[:, -1, :], np.mean(seq, axis=1)])
            prob = float(self.xgb.predict_proba(hybrid)[0, 1])
            atds_out = self.atds.step(prob, ts)
            if not face_ok:
                state_str = "NO FACE (CARRY)"
            elif atds_out.sustained_drowsy:
                state_str = "DROWSY ALERT!"
            elif atds_out.above_threshold:
                state_str = "DROWSY (TRANSIENT)"
            else:
                state_str = "ALERT"

        dt_ms = (time.perf_counter() - t0) * 1000.0
        inst_fps = 1000.0 / max(dt_ms, 1e-4)
        self.fps_hist.append(inst_fps)
        smooth_fps = float(np.mean(self.fps_hist))

        return {
            "face_detected": face_ok,
            "ear": float(vec[2]),
            "mar": float(vec[7]),
            "perclos": float(vec[3]),
            "raw_prob": float(prob),
            "atds_score": float(atds_out.atds_score),
            "severity": int(atds_out.severity_level),
            "alert_triggered": bool(atds_out.alert_triggered),
            "state": state_str,
            "fps": smooth_fps,
            "latency_ms": dt_ms,
        }

    @staticmethod
    def draw_overlay(frame: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        out = frame.copy()
        color = (0, 0, 255) if "DROWSY" in info["state"] else (0, 200, 0)
        cv2.rectangle(out, (10, 10), (350, 155), (20, 20, 20), -1)
        cv2.rectangle(out, (10, 10), (350, 155), color, 2)
        lines = [
            f"State : {info['state']}",
            f"ATDS  : {info['atds_score']:.3f} (Raw={info['raw_prob']:.3f})",
            f"EAR   : {info['ear']:.3f} | MAR: {info['mar']:.3f}",
            f"PERCLOS: {info['perclos']:.2f} | Sev: L{info['severity']}",
            f"FPS   : {info['fps']:.1f} ({info['latency_ms']:.1f} ms)",
        ]
        for idx, text in enumerate(lines):
            cv2.putText(out, text, (20, 36 + idx * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 2)
        return out

    def close(self) -> None:
        self.extractor.close()

    def __enter__(self) -> "RealtimeDrowsinessRunner":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
