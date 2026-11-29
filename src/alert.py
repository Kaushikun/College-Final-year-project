"""
GPIO + USB Speaker Alert Module for Raspberry Pi 5 (with safe laptop fallback).

Hardware wiring assumptions (see docs/pi_deployment.md):
  - Active buzzer driven via NPN transistor (2N2222 / BC547) with ~1 kOhm base resistor.
  - Status LED connected in series with a 220-330 Ohm current-limiting resistor.
  - USB speaker for WAV playback (Raspberry Pi 5 has no 3.5 mm jack).
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from src.utils import resolve_path


@dataclass
class AlertDispatchResult:
    dispatched: bool
    reason: str
    dispatch_latency_ms: float
    gpio_active: bool
    audio_attempted: bool


class AlertController:
    """
    Cooldown-guarded hardware (gpiozero buzzer + LED) and audio alert controller.
    Falls back cleanly to console logging when running on a laptop without GPIO.
    """

    def __init__(
        self,
        buzzer_pin: int = 17,
        led_pin: int = 27,
        wav_path: str | Path = "assets/alert.wav",
        cooldown_seconds: float = 6.0,
        pulse_seconds: float = 0.5,
        enable_gpio: bool = True,
        enable_audio: bool = True,
        active_high: bool = True,
    ) -> None:
        self.buzzer_pin = int(buzzer_pin)
        self.led_pin = int(led_pin)
        self.wav_path = resolve_path(wav_path)
        self.cooldown_seconds = float(cooldown_seconds)
        self.pulse_seconds = float(pulse_seconds)
        self.enable_audio = bool(enable_audio)
        self.last_alert_time: float | None = None

        self._buzzer = None
        self._led = None
        self.gpio_available = False

        if enable_gpio:
            self._init_gpio(active_high=active_high)

    def _init_gpio(self, active_high: bool = True) -> None:
        try:
            from gpiozero import DigitalOutputDevice, LED

            self._buzzer = DigitalOutputDevice(self.buzzer_pin, active_high=active_high, initial_value=False)
            self._led = LED(self.led_pin, active_high=active_high, initial_value=False)
            self.gpio_available = True
        except Exception:
            self._buzzer = None
            self._led = None
            self.gpio_available = False

    def _play_audio_async(self) -> bool:
        if not self.enable_audio or not self.wav_path.is_file():
            return False

        def _worker() -> None:
            system = platform.system()
            try:
                if system == "Linux" and shutil.which("aplay"):
                    subprocess.run(["aplay", "-q", str(self.wav_path)], check=False, timeout=5)
                elif system == "Windows":
                    import winsound

                    winsound.PlaySound(str(self.wav_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
                elif shutil.which("ffplay"):
                    subprocess.run(
                        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(self.wav_path)],
                        check=False,
                        timeout=5,
                    )
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def _pulse_gpio_async(self) -> None:
        if not self.gpio_available:
            return

        def _pulse() -> None:
            try:
                if self._buzzer is not None:
                    self._buzzer.on()
                if self._led is not None:
                    self._led.on()
                time.sleep(max(0.05, self.pulse_seconds))
            finally:
                if self._buzzer is not None:
                    self._buzzer.off()
                if self._led is not None:
                    self._led.off()

        threading.Thread(target=_pulse, daemon=True).start()

    def set_led_state(self, active: bool) -> None:
        """Set steady LED state (e.g., transient drowsiness warning without buzzer)."""
        if self._led is not None:
            if active:
                self._led.on()
            else:
                self._led.off()

    def trigger(self, atds_alert: bool, timestamp: float | None = None, severity: int = 2) -> AlertDispatchResult:
        """
        Fire buzzer/LED/audio when `atds_alert` is True and cooldown has elapsed.
        """
        t0 = time.perf_counter()
        now = float(timestamp) if timestamp is not None else t0

        if not atds_alert:
            return AlertDispatchResult(
                dispatched=False,
                reason="no_alert",
                dispatch_latency_ms=0.0,
                gpio_active=self.gpio_available,
                audio_attempted=False,
            )

        if self.last_alert_time is not None and (now - self.last_alert_time) < self.cooldown_seconds:
            return AlertDispatchResult(
                dispatched=False,
                reason="cooldown_active",
                dispatch_latency_ms=0.0,
                gpio_active=self.gpio_available,
                audio_attempted=False,
            )

        self.last_alert_time = now
        self._pulse_gpio_async()
        audio_ok = self._play_audio_async()

        if not self.gpio_available:
            print(f"[ALERT FALLBACK | Sev L{severity}] DROWSINESS ALERT TRIGGERED (no GPIO hardware)", flush=True)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return AlertDispatchResult(
            dispatched=True,
            reason="triggered",
            dispatch_latency_ms=round(latency_ms, 4),
            gpio_active=self.gpio_available,
            audio_attempted=audio_ok,
        )

    def close(self) -> None:
        if self._buzzer is not None:
            try:
                self._buzzer.off()
                self._buzzer.close()
            except Exception:
                pass
            self._buzzer = None
        if self._led is not None:
            try:
                self._led.off()
                self._led.close()
            except Exception:
                pass
            self._led = None

    def __enter__(self) -> "AlertController":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
