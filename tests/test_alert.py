"""Unit tests for the GPIO/audio AlertController and console fallback."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.alert import AlertController


def test_alert_controller_cooldown_and_fallback():
    ctrl = AlertController(
        buzzer_pin=17,
        led_pin=27,
        wav_path="assets/alert.wav",
        cooldown_seconds=5.0,
        pulse_seconds=0.05,
        enable_gpio=False,   # Safe offline test without GPIO hardware
        enable_audio=False,  # Silent during automated pytest
    )
    assert ctrl.gpio_available is False

    # No alert requested -> not dispatched
    r0 = ctrl.trigger(False, timestamp=1.0)
    assert r0.dispatched is False
    assert r0.reason == "no_alert"

    # First alert -> dispatched
    r1 = ctrl.trigger(True, timestamp=2.0, severity=3)
    assert r1.dispatched is True
    assert r1.reason == "triggered"

    # Within 5.0s cooldown -> suppressed
    r2 = ctrl.trigger(True, timestamp=4.5, severity=3)
    assert r2.dispatched is False
    assert r2.reason == "cooldown_active"

    # After 5.0s cooldown -> dispatched again
    r3 = ctrl.trigger(True, timestamp=7.1, severity=3)
    assert r3.dispatched is True
    ctrl.close()
