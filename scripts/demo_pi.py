"""
Raspberry Pi 5 Real-Time Driver Drowsiness Demo with GPIO + USB Speaker Alerts.

Supports both `stats_xgb` (default, lighter and highest-accuracy model without PyTorch)
and `gru_xgb`, plus `--no-display` for headless / systemd boot execution.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.alert import AlertController
from src.realtime_inference import RealtimeDrowsinessRunner
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Raspberry Pi 5 real-time drowsiness demo with GPIO/audio alerts.")
    parser.add_argument("--config", type=str, default="configs/pi.yaml", help="Path to Pi YAML config.")
    parser.add_argument("--model", choices=("stats_xgb", "gru_xgb"), default=None, help="Override inference backend.")
    parser.add_argument("--camera", type=int, default=None, help="Override webcam index.")
    parser.add_argument("--source", type=str, default=None, help="Optional video file instead of webcam.")
    parser.add_argument("--output", type=str, default=None, help="Optional annotated MP4 output path.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit (0 = unlimited).")
    parser.add_argument("--no-display", action="store_true", help="Run headlessly without OpenCV GUI window.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cam_cfg = cfg.get("camera", {})
    hw_cfg = cfg.get("hardware", {})
    gpio_cfg = hw_cfg.get("gpio", {})
    audio_cfg = hw_cfg.get("audio", {})

    source = args.source if args.source is not None else (args.camera if args.camera is not None else int(cam_cfg.get("index", 0)))
    cap = cv2.VideoCapture(source)
    if args.source is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg.get("width", 640)))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg.get("height", 480)))
        cap.set(cv2.CAP_PROP_FPS, int(cam_cfg.get("fps", 30)))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    frame_count = 0
    alert_ctrl = AlertController(
        buzzer_pin=int(gpio_cfg.get("buzzer_pin", 17)),
        led_pin=int(gpio_cfg.get("led_pin", 27)),
        wav_path=audio_cfg.get("wav_path", "assets/alert.wav"),
        cooldown_seconds=float(cfg["atds"]["cooldown_seconds"]),
        pulse_seconds=float(gpio_cfg.get("pulse_seconds", 0.5)),
        enable_gpio=bool(gpio_cfg.get("enabled", True)),
        enable_audio=bool(audio_cfg.get("enabled", True)),
        active_high=bool(gpio_cfg.get("active_high", True)),
    )

    try:
        with RealtimeDrowsinessRunner(config_path=args.config, model_backend=args.model) as runner:
            print(
                f"Pi demo started (backend={runner.model_backend}, gpio={alert_ctrl.gpio_available}, display={not args.no_display})",
                flush=True,
            )
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if args.source is None:
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                info = runner.process_frame(frame, timestamp=now)
                alert_ctrl.set_led_state(info["above_threshold"] and not info["alert_triggered"])
                dispatch = alert_ctrl.trigger(info["alert_triggered"], timestamp=now, severity=info["severity"])
                if dispatch.dispatched:
                    print(
                        f"[Frame {frame_count}] ALERT dispatched | ATDS={info['atds_score']:.3f} "
                        f"| dispatch_latency={dispatch.dispatch_latency_ms:.3f} ms | FPS={info['fps']:.1f}",
                        flush=True,
                    )

                if args.output or not args.no_display:
                    vis = runner.draw_overlay(frame, info)
                    if args.output:
                        if writer is None:
                            h, w = vis.shape[:2]
                            out_p = Path(args.output)
                            out_p.parent.mkdir(parents=True, exist_ok=True)
                            writer = cv2.VideoWriter(str(out_p), cv2.VideoWriter_fourcc(*"mp4v"), float(cam_cfg.get("fps", 30)), (w, h))
                        writer.write(vis)
                    if not args.no_display:
                        cv2.imshow("ATDS Pi Driver Drowsiness Demo (Q/Esc to quit)", vis)
                        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                            break
                elif frame_count % 30 == 0:
                    print(
                        f"[Frame {frame_count}] state={info['state']} ATDS={info['atds_score']:.3f} FPS={info['fps']:.1f}",
                        flush=True,
                    )

                frame_count += 1
                if args.max_frames > 0 and frame_count >= args.max_frames:
                    break
    finally:
        alert_ctrl.close()
        if writer is not None:
            writer.release()
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
