"""21-dimensional facial landmark dynamics feature extraction and graph node construction."""

from __future__ import annotations

from collections import deque
from typing import Any

import cv2
import numpy as np

from src.landmarks import (
    GRAPH_LANDMARK_INDICES,
    HEAD_POSE_IDX,
    LEFT_EYE_IDX,
    MOUTH_BOTTOM,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    MOUTH_TOP,
    RIGHT_EYE_IDX,
)


FEATURE_NAMES_21 = [
    "left_ear",
    "right_ear",
    "mean_ear",
    "perclos",
    "blink_rate",
    "blink_duration",
    "ear_velocity",
    "mar",
    "yawn_indicator",
    "mar_velocity",
    "pitch",
    "yaw",
    "roll",
    "pitch_velocity",
    "yaw_velocity",
    "roll_velocity",
    "landmark_disp_mean",
    "landmark_disp_var",
    "ear_rolling_mean",
    "ear_rolling_std",
    "eye_closure_streak_sec",
]

_MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),           # nose tip
        (0.0, -330.0, -65.0),      # chin
        (-225.0, 170.0, -135.0),   # left eye corner
        (225.0, 170.0, -135.0),    # right eye corner
        (-150.0, -150.0, -125.0),  # left mouth corner
        (150.0, -150.0, -125.0),   # right mouth corner
    ],
    dtype=np.float64,
)


def compute_ear(eye_pts_2d: np.ndarray) -> float:
    """Compute Eye Aspect Ratio (Soukupova & Cech, 2016) from 6 (x, y) coordinates."""
    p1, p2, p3, p4, p5, p6 = eye_pts_2d[:6]
    v1 = float(np.linalg.norm(p2 - p6))
    v2 = float(np.linalg.norm(p3 - p5))
    h = float(np.linalg.norm(p1 - p4))
    if h <= 1e-8:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def compute_mar(coords_px: np.ndarray) -> float:
    """Compute Mouth Aspect Ratio from inner lip top/bottom and corners."""
    top = coords_px[MOUTH_TOP]
    bottom = coords_px[MOUTH_BOTTOM]
    left = coords_px[MOUTH_LEFT]
    right = coords_px[MOUTH_RIGHT]
    h = float(np.linalg.norm(left - right))
    if h <= 1e-8:
        return 0.0
    v = float(np.linalg.norm(top - bottom))
    return v / h


def estimate_head_pose(coords_px: np.ndarray, frame_w: int, frame_h: int) -> tuple[float, float, float]:
    """Estimate head pose (pitch, yaw, roll) in degrees via EPnP/Iterative solvePnP."""
    image_points = np.array(
        [
            coords_px[HEAD_POSE_IDX["nose_tip"]],
            coords_px[HEAD_POSE_IDX["chin"]],
            coords_px[HEAD_POSE_IDX["left_eye_corner"]],
            coords_px[HEAD_POSE_IDX["right_eye_corner"]],
            coords_px[HEAD_POSE_IDX["left_mouth_corner"]],
            coords_px[HEAD_POSE_IDX["right_mouth_corner"]],
        ],
        dtype=np.float64,
    )
    focal = float(frame_w)
    center = (frame_w / 2.0, frame_h / 2.0)
    camera_matrix = np.array(
        [[focal, 0.0, center[0]], [0.0, focal, center[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(
        _MODEL_POINTS_3D, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    pose_mat = cv2.hconcat((rmat, np.zeros((3, 1), dtype=np.float64)))
    _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(pose_mat)
    pitch, yaw, roll = [float(a[0]) for a in euler]
    if pitch > 90.0:
        pitch -= 180.0
    elif pitch < -90.0:
        pitch += 180.0
    return pitch, yaw, roll


def normalize_graph_landmarks(landmarks_norm: np.ndarray) -> np.ndarray:
    """
    Extract the 22-node anatomical landmark subset and normalize by nose-tip centering
    and inter-ocular scale so ST-GCN is translation/scale invariant.
    Returns shape (22, 3).
    """
    subset = landmarks_norm[GRAPH_LANDMARK_INDICES].astype(np.float32)  # (22, 3)
    nose = landmarks_norm[HEAD_POSE_IDX["nose_tip"]].astype(np.float32)
    l_eye = landmarks_norm[HEAD_POSE_IDX["left_eye_corner"]][:2]
    r_eye = landmarks_norm[HEAD_POSE_IDX["right_eye_corner"]][:2]
    iod = float(np.linalg.norm(l_eye - r_eye))
    scale = max(iod, 1e-4)
    return ((subset - nose) / scale).astype(np.float32)


class TemporalFeatureState:
    """
    Stateful per-clip / per-stream extractor that converts per-frame 468 MediaPipe
    landmarks into the 21-dimensional temporal feature vector.

    No-face policy (`carry_forward_and_flag`):
      - If face detection fails for <= `max_missing_streak` consecutive frames,
        the previous spatial state (EAR, MAR, pose) is carried forward with zero
        instantaneous velocities and zero facial motion; temporal counters advance
        by `dt`.
      - If missing streak exceeds `max_missing_streak` (or occurs on frame 0),
        neutral baseline values are emitted (`EAR=0.30, MAR=0.18, pose=0`).
    """

    def __init__(
        self,
        ear_threshold: float = 0.21,
        mar_threshold: float = 0.60,
        ear_consec_frames: int = 3,
        perclos_window_sec: float = 10.0,
        rolling_window_frames: int = 15,
        max_missing_streak: int = 10,
    ) -> None:
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold
        self.ear_consec_frames = ear_consec_frames
        self.perclos_window_sec = perclos_window_sec
        self.rolling_window_frames = rolling_window_frames
        self.max_missing_streak = max_missing_streak
        self.reset()

    def reset(self) -> None:
        self.prev_time: float | None = None
        self.prev_mean_ear: float | None = None
        self.prev_mar: float | None = None
        self.prev_pose: tuple[float, float, float] | None = None
        self.prev_landmarks_scaled: np.ndarray | None = None

        self.ear_history: deque[float] = deque(maxlen=self.rolling_window_frames)
        self.perclos_events: deque[tuple[float, bool]] = deque()
        self.blink_timestamps: deque[float] = deque()

        self.closed_frame_count = 0
        self.closed_start_time: float | None = None
        self.last_blink_duration = 0.0
        self.eye_closure_streak_sec = 0.0
        self.yawn_start_time: float | None = None

        self.missing_streak = 0
        self.last_valid_spatial: tuple[float, float, float, float, float, float, float] | None = None
        self.last_valid_graph: np.ndarray = np.zeros((len(GRAPH_LANDMARK_INDICES), 3), dtype=np.float32)

    def _update_perclos(self, timestamp: float, is_closed: bool) -> float:
        self.perclos_events.append((timestamp, is_closed))
        cutoff = timestamp - self.perclos_window_sec
        while len(self.perclos_events) > 1 and self.perclos_events[0][0] < cutoff:
            self.perclos_events.popleft()
        if len(self.perclos_events) <= 1:
            return 1.0 if is_closed else 0.0
        total_closed = sum(1 for _, c in self.perclos_events if c)
        return float(total_closed / len(self.perclos_events))

    def step(
        self,
        landmarks_norm: np.ndarray | None,
        frame_w: int,
        frame_h: int,
        timestamp: float,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """
        Process one frame and return `(feature_vec_21, graph_nodes_22x3, face_detected)`.
        """
        dt = max(timestamp - self.prev_time, 1.0 / 60.0) if self.prev_time is not None else (1.0 / 30.0)

        if landmarks_norm is not None:
            self.missing_streak = 0
            coords_px = landmarks_norm[:, :2] * np.array([frame_w, frame_h], dtype=np.float32)
            left_ear = compute_ear(coords_px[LEFT_EYE_IDX])
            right_ear = compute_ear(coords_px[RIGHT_EYE_IDX])
            mean_ear = 0.5 * (left_ear + right_ear)
            mar = compute_mar(coords_px)
            pitch, yaw, roll = estimate_head_pose(coords_px, frame_w, frame_h)

            # Scale-invariant landmark displacement normalized by inter-ocular distance
            l_corner = coords_px[HEAD_POSE_IDX["left_eye_corner"]]
            r_corner = coords_px[HEAD_POSE_IDX["right_eye_corner"]]
            iod = max(float(np.linalg.norm(l_corner - r_corner)), 1.0)
            nose = coords_px[HEAD_POSE_IDX["nose_tip"]]
            centered_scaled = (coords_px - nose) / iod

            if self.prev_landmarks_scaled is not None:
                disp = np.linalg.norm(centered_scaled - self.prev_landmarks_scaled, axis=1) / dt
                disp_mean = float(np.mean(disp))
                disp_var = float(np.var(disp))
            else:
                disp_mean = 0.0
                disp_var = 0.0

            self.prev_landmarks_scaled = centered_scaled
            self.last_valid_spatial = (left_ear, right_ear, mean_ear, mar, pitch, yaw, roll)
            graph_nodes = normalize_graph_landmarks(landmarks_norm)
            self.last_valid_graph = graph_nodes
            face_detected = True
        else:
            self.missing_streak += 1
            face_detected = False
            disp_mean = 0.0
            disp_var = 0.0
            if self.last_valid_spatial is not None and self.missing_streak <= self.max_missing_streak:
                left_ear, right_ear, mean_ear, mar, pitch, yaw, roll = self.last_valid_spatial
                graph_nodes = self.last_valid_graph
            else:
                left_ear, right_ear, mean_ear, mar = 0.30, 0.30, 0.30, 0.18
                pitch, yaw, roll = 0.0, 0.0, 0.0
                graph_nodes = np.zeros((len(GRAPH_LANDMARK_INDICES), 3), dtype=np.float32)

        is_closed = mean_ear < self.ear_threshold
        perclos = self._update_perclos(timestamp, is_closed)

        # Blink dynamics
        if is_closed:
            if self.closed_frame_count == 0:
                self.closed_start_time = timestamp
            self.closed_frame_count += 1
            self.eye_closure_streak_sec = timestamp - (self.closed_start_time or timestamp)
        else:
            if self.closed_frame_count >= self.ear_consec_frames and self.closed_start_time is not None:
                self.last_blink_duration = max(0.0, timestamp - self.closed_start_time)
                self.blink_timestamps.append(timestamp)
            self.closed_frame_count = 0
            self.closed_start_time = None
            self.eye_closure_streak_sec = 0.0

        while self.blink_timestamps and self.blink_timestamps[0] < (timestamp - 60.0):
            self.blink_timestamps.popleft()
        blink_rate = float(len(self.blink_timestamps))

        # Yawn indicator (1.0 when MAR > threshold, smoothed or persisted >= 0.4s)
        yawn_indicator = 1.0 if mar > self.mar_threshold else 0.0

        # Temporal velocities (dt-scaled so sparse video frames retain physical units/s)
        if face_detected and self.prev_mean_ear is not None:
            ear_vel = (mean_ear - self.prev_mean_ear) / dt
            mar_vel = (mar - self.prev_mar) / dt
            pitch_vel = (pitch - self.prev_pose[0]) / dt
            yaw_vel = (yaw - self.prev_pose[1]) / dt
            roll_vel = (roll - self.prev_pose[2]) / dt
        else:
            ear_vel = mar_vel = pitch_vel = yaw_vel = roll_vel = 0.0

        self.prev_time = timestamp
        self.prev_mean_ear = mean_ear
        self.prev_mar = mar
        self.prev_pose = (pitch, yaw, roll)

        self.ear_history.append(mean_ear)
        ear_arr = np.asarray(self.ear_history, dtype=np.float32)
        ear_rolling_mean = float(np.mean(ear_arr))
        ear_rolling_std = float(np.std(ear_arr))

        vec = np.array(
            [
                left_ear,
                right_ear,
                mean_ear,
                perclos,
                blink_rate,
                self.last_blink_duration,
                ear_vel,
                mar,
                yawn_indicator,
                mar_vel,
                pitch,
                yaw,
                roll,
                pitch_vel,
                yaw_vel,
                roll_vel,
                disp_mean,
                disp_var,
                ear_rolling_mean,
                ear_rolling_std,
                self.eye_closure_streak_sec,
            ],
            dtype=np.float32,
        )
        return vec, graph_nodes, face_detected
