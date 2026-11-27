"""Stage 7: Live Webcam Real-Time Driver Drowsiness Detection Demo."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.realtime_inference import RealtimeDrowsinessRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Live webcam driver drowsiness demo.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--output", type=str, default=None, help="Optional path to save annotated MP4.")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    writer = None
    with RealtimeDrowsinessRunner(config_path=args.config) as runner:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                info = runner.process_frame(frame, timestamp=time.perf_counter())
                vis = runner.draw_overlay(frame, info)

                if args.output:
                    if writer is None:
                        h, w = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args.output, fourcc, 30.0, (w, h))
                    writer.write(vis)

                cv2.imshow("ATDS Driver Drowsiness Demo (Press Q or Esc to quit)", vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        finally:
            if writer is not None:
                writer.release()
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
