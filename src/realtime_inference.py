"""Shared real-time CPU inference engine for webcam, video-file, and Raspberry Pi demos."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import xgboost as xgb

from src.atds import AdaptiveTemporalDrowsinessScore
from src.features import TemporalFeatureState
from src.landmarks import MediaPipeLandmarkExtractor
from src.utils import load_config, resolve_path


def _summarize_window_stats(X: np.ndarray) -> np.ndarray:
    mean_v = np.mean(X, axis=1)
    std_v = np.std(X, axis=1)
    min_v = np.min(X, axis=1)
    max_v = np.max(X, axis=1)
    delta_v = X[:, -1, :] - X[:, 0, :]
    return np.hstack([mean_v, std_v, min_v, max_v, delta_v]).astype(np.float32)


class RealtimeDrowsinessRunner:
    """
    Real-time frame-by-frame MediaPipe -> 21-dim -> (stats_xgb or gru_xgb) -> ATDS runner.
    When `model_backend='stats_xgb'`, PyTorch is not imported or required at runtime.
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        models_dir: str | Path | None = None,
        model_backend: str | None = None,
    ):
        self.cfg = load_config(config_path)
        mdir = Path(models_dir) if models_dir else (resolve_path(self.cfg["paths"]["results_dir"]) / "models")
        cfg_backend = self.cfg.get("inference", {}).get("model_backend", "gru_xgb")
        self.model_backend = (model_backend or cfg_backend).lower()
        if self.model_backend not in {"gru_xgb", "stats_xgb"}:
            raise ValueError(f"Unsupported model_backend={self.model_backend}; expected 'gru_xgb' or 'stats_xgb'.")

        self.scaler = joblib.load(mdir / "scaler.pkl")
        self.gru = None
        self._torch = None

        if self.model_backend == "gru_xgb":
            import torch
            from src.models.sequence_models import GRUEncoder

            self._torch = torch
            torch.set_num_threads(int(self.cfg["project"]["num_threads"]))
            ckpt = torch.load(mdir / "proposed_gru_encoder.pt", map_location="cpu", weights_only=True)
            self.gru = GRUEncoder(ckpt["input_dim"], ckpt["hidden_dim"], ckpt["num_layers"], ckpt["dropout"])
            self.gru.load_state_dict(ckpt["model_state_dict"])
            self.gru.eval()
            self.xgb = xgb.XGBClassifier()
            self.xgb.load_model(str(mdir / "proposed_xgb_head.json"))
        else:
            self.xgb = xgb.XGBClassifier(n_jobs=int(self.cfg["project"]["num_threads"]))
            self.xgb.load_model(str(mdir / "baseline_stats_xgb.json"))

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
            if self.model_backend == "gru_xgb":
                with self._torch.no_grad():
                    _, emb = self.gru(self._torch.from_numpy(seq))
                hybrid = np.hstack([emb.numpy(), seq[:, -1, :], np.mean(seq, axis=1)])
                prob = float(self.xgb.predict_proba(hybrid)[0, 1])
            else:
                prob = float(self.xgb.predict_proba(_summarize_window_stats(seq))[0, 1])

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
            "above_threshold": bool(atds_out.above_threshold),
            "sustained_drowsy": bool(atds_out.sustained_drowsy),
            "alert_triggered": bool(atds_out.alert_triggered),
            "state": state_str,
            "model_backend": self.model_backend,
            "fps": smooth_fps,
            "latency_ms": dt_ms,
        }

    @staticmethod
    def draw_overlay(frame: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        out = frame.copy()
        color = (0, 0, 255) if "DROWSY" in info["state"] else (0, 200, 0)
        cv2.rectangle(out, (10, 10), (370, 175), (20, 20, 20), -1)
        cv2.rectangle(out, (10, 10), (370, 175), color, 2)
        lines = [
            f"State : {info['state']}",
            f"Model : {info['model_backend']}",
            f"ATDS  : {info['atds_score']:.3f} (Raw={info['raw_prob']:.3f})",
            f"EAR   : {info['ear']:.3f} | MAR: {info['mar']:.3f}",
            f"PERCLOS: {info['perclos']:.2f} | Sev: L{info['severity']}",
            f"FPS   : {info['fps']:.1f} ({info['latency_ms']:.1f} ms)",
        ]
        for idx, text in enumerate(lines):
            cv2.putText(out, text, (20, 34 + idx * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2)
        return out

    def close(self) -> None:
        self.extractor.close()

    def __enter__(self) -> "RealtimeDrowsinessRunner":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
