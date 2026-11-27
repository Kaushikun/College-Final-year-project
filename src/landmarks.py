"""MediaPipe Face Mesh (468+ landmarks) extraction using Tasks API or legacy Solutions API."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from src.utils import resolve_path


# 22-node anatomical facial graph subset (indices in MediaPipe 468-landmark topology)
GRAPH_LANDMARK_INDICES = [
    # Left eye (6): 0..5
    362, 385, 387, 263, 373, 380,
    # Right eye (6): 6..11
    33, 160, 158, 133, 153, 144,
    # Mouth (6): 12..17
    78, 13, 308, 14, 61, 291,
    # Pose / frame anchors (4): 18..21 -> nose tip, chin, left brow/outer, right brow/outer
    1, 152, 226, 446,
]

LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308

HEAD_POSE_IDX = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_corner": 226,
    "right_eye_corner": 446,
    "left_mouth_corner": 61,
    "right_mouth_corner": 291,
}


class MediaPipeLandmarkExtractor:
    """
    Extracts 468 normalized (x, y, z) facial landmarks from BGR frames.
    Uses `mediapipe.tasks.vision.FaceLandmarker` (MediaPipe >= 0.10.15) with
    automatic fallback to `mp.solutions.face_mesh` if available.
    """

    def __init__(
        self,
        model_asset_path: str | Path = "assets/face_landmarker.task",
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.backend = None
        self._landmarker = None
        self._face_mesh = None

        task_path = resolve_path(model_asset_path)
        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision") and task_path.is_file():
            base_options = mp.tasks.BaseOptions(model_asset_path=str(task_path))
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
            self.backend = "mediapipe_tasks_face_landmarker"
        elif hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.backend = "mediapipe_legacy_face_mesh"
        else:
            raise RuntimeError(
                f"No MediaPipe face landmark backend available. Missing task file: {task_path}"
            )

    def extract(self, bgr_frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Return array of shape (468, 3) in normalized image coordinates (x, y, z),
        or None if no face is detected.
        """
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        if self.backend == "mediapipe_tasks_face_landmarker":
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
            if not result.face_landmarks:
                return None
            lms = result.face_landmarks[0][:468]
            return np.asarray([(lm.x, lm.y, lm.z) for lm in lms], dtype=np.float32)

        result = self._face_mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        lms = result.multi_face_landmarks[0].landmark[:468]
        return np.asarray([(lm.x, lm.y, lm.z) for lm in lms], dtype=np.float32)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None

    def __enter__(self) -> "MediaPipeLandmarkExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
