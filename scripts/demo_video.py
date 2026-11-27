"""Stage 7: Video-file (or NTHU-DDD test frame sequence) inference demo with ATDS/FPS overlay."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.realtime_inference import RealtimeDrowsinessRunner
from src.utils import load_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ATDS drowsiness inference on a video or NTHU-DDD test clip.")
    parser.add_argument("--input", type=str, default=None, help="Path to input video file (.mp4/.avi). If omitted, synthesizes clip from NTHU-DDD test frames.")
    parser.add_argument("--output", type=str, default="results/demo_output.mp4", help="Output annotated MP4 path.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--max-frames", type=int, default=300, help="Maximum frames to process.")
    parser.add_argument("--show", action="store_true", help="Display annotated frames in a GUI window.")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)

    if args.input:
        cap = cv2.VideoCapture(args.input)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {args.input}")
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

        def frame_iter():
            idx = 0
            while idx < args.max_frames:
                ok, fr = cap.read()
                if not ok:
                    break
                yield fr, idx / fps_in
                idx += 1
    else:
        # Build a continuous held-out test clip from Subject 005 (alert -> drowsy transition)
        df = pd.read_csv(resolve_path(cfg["paths"]["manifests_dir"]) / "nthu_full_frames.csv")
        df_te = df[df["split"] == "test"]
        alert_seg = df_te[(df_te["label"] == 0) & (df_te["segment_length"] >= 90)].iloc[:90]
        drowsy_seg = df_te[(df_te["label"] == 1) & (df_te["segment_length"] >= 120)].iloc[:150]
        clip_df = pd.concat([alert_seg, drowsy_seg], ignore_index=True).iloc[: args.max_frames]
        fps_in = 15.0

        def frame_iter():
            for idx, row in enumerate(clip_df.itertuples(index=False)):
                fr = cv2.imread(row.path)
                if fr is not None:
                    yield fr, idx / fps_in

    writer = None
    processed = 0
    fps_vals = []
    with RealtimeDrowsinessRunner(config_path=args.config) as runner:
        for fr, ts in frame_iter():
            info = runner.process_frame(fr, timestamp=ts)
            vis = runner.draw_overlay(fr, info)
            if writer is None:
                h, w = vis.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps_in, (w, h))
            writer.write(vis)
            fps_vals.append(info["fps"])
            processed += 1
            if args.show:
                cv2.imshow("ATDS Video Demo", vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

    if writer is not None:
        writer.release()
    if args.input:
        cap.release()
    if args.show:
        cv2.destroyAllWindows()

    mean_fps = sum(fps_vals) / max(len(fps_vals), 1)
    print(f"=== DEMO VIDEO SAVED: {out_path} ({processed} frames, mean overlay FPS={mean_fps:.2f}) ===")


if __name__ == "__main__":
    main()
