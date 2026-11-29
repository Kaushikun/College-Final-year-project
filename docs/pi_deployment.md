# Raspberry Pi 5 Edge Deployment & Benchmarking Guide

This guide documents hardware wiring, OS setup, `systemd` autostart, and empirical measurement commands for running the ATDS Driver Drowsiness Detection pipeline on a **Raspberry Pi 5 (64-bit Raspberry Pi OS)**.

---

## 1. Hardware Wiring & Electrical Safety Notes

Raspberry Pi 5 GPIO pins operate at **3.3 V** and low current (~16 mA max per pin). **Never** connect an inductive/high-current active buzzer directly to a GPIO pin.

### Bill of Materials & Pinout (`configs/pi.yaml`)
- **Active Buzzer (BCM `GPIO 17`, Physical Pin `11`)**:
  - Drive through an NPN transistor (**2N2222** or **BC547**) with a **~1 kΩ** base resistor:
    - `GPIO 17` → `1 kΩ` resistor → Transistor Base (`B`)
    - Transistor Emitter (`E`) → `GND` (Physical Pin `9` / `14`)
    - `5 V` (Physical Pin `2`/`4`) → Buzzer `+` → Buzzer `-` → Transistor Collector (`C`)
- **Warning LED (BCM `GPIO 27`, Physical Pin `13`)**:
  - `GPIO 27` → **220–330 Ω** series resistor → LED Anode (`+`) → LED Cathode (`-`) → `GND`
- **USB Speaker**:
  - Raspberry Pi 5 has **no 3.5 mm analog audio jack**; connect a USB speaker for `assets/alert.wav` playback via ALSA (`aplay`).
- **USB Webcam**:
  - Configure capture at `640×480` (`configs/pi.yaml`). If using a `1080p` camera, cap capture to `480p` or `720p` so MediaPipe inference stays fast.
- **Cooling**:
  - Install the Raspberry Pi 5 active cooler / heatsink case and monitor CPU temperature during benchmarks to verify zero thermal throttling.
- **Optional Arduino UNO (`Rs 225`)**:
  - Optional. The Pi 5 GPIO pins drive the buzzer and LED directly; retain an Arduino UNO only if project requirements mandate a separate serial alert controller.

---

## 2. Software Setup on 64-Bit Raspberry Pi OS

```bash
# 1. Update OS & install ALSA + GPIO system libraries
sudo apt update && sudo apt install -y python3-venv python3-pip alsa-utils libgl1 libglib2.0-0 python3-lgpio

# 2. Clone repository and create virtual environment
git clone https://github.com/Kaushikun/College-Final-year-project.git
cd College-Final-year-project
python3 -m venv .venv
source .venv/bin/activate

# 3. Install ARM64 dependencies & verify imports
pip install --upgrade pip
pip install -r requirements-pi.txt
python -c "import mediapipe, torch, xgboost, cv2, gpiozero; print('All Pi dependencies imported OK')"
```

> **Tip (`stats_xgb` vs `gru_xgb`):** In `configs/pi.yaml`, `inference.model_backend` defaults to **`stats_xgb`** (`XGBoost (Window Stats)`), which does not require PyTorch at runtime and achieved the strongest held-out metrics on NTHU-DDD (`0.8773` LOSO ROC-AUC). Pass `--model gru_xgb` if you specifically want the 2-layer GRU + XGBoost hybrid.

---

## 3. Running the Pi Demo

**With display (HDMI monitor):**
```bash
python scripts/demo_pi.py --config configs/pi.yaml
```

**Headless mode (no monitor / SSH):**
```bash
python scripts/demo_pi.py --config configs/pi.yaml --no-display
```

**Test USB speaker audio independently:**
```bash
aplay assets/alert.wav
```

---

## 4. Optional Auto-Start on Boot (`systemd`)

Create `/etc/systemd/system/atds-drowsiness.service` (replace `<USER>` and `<REPO_PATH>`):

```ini
[Unit]
Description=ATDS Driver Drowsiness Detection (Raspberry Pi 5)
After=multi-user.target sound.target

[Service]
Type=simple
User=<USER>
WorkingDirectory=<REPO_PATH>
ExecStart=<REPO_PATH>/.venv/bin/python scripts/demo_pi.py --config configs/pi.yaml --no-display
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable atds-drowsiness.service
sudo systemctl start atds-drowsiness.service
journalctl -u atds-drowsiness.service -f
```

---

## 5. Required Measurements to Record on the Pi 5

Run the following on the physical Pi 5 and commit/save the generated files under `results/pi/`:

1. **Per-stage latency, end-to-end FPS, peak memory, and thermal snapshot:**
   ```bash
   python scripts/benchmark_efficiency.py --config configs/pi.yaml --output-dir results/pi --image assets/sample_frame.jpg
   ```
   Outputs saved to `results/pi/metrics/efficiency_profile.json`, `results/pi/tables/efficiency_benchmark.csv`, and `results/pi/plots/latency_and_fps.png`.

2. **Sustained thermal & throttling check during a 10-minute run:**
   ```bash
   watch -n 5 "vcgencmd measure_temp && vcgencmd get_throttled"
   ```
   Confirm `throttled=0x0` (no undervoltage or thermal throttling).

3. **Live multi-person false-alarm test (with & without glasses):**
   Run `python scripts/demo_pi.py --config configs/pi.yaml` across multiple alert and drowsy volunteers, recording false alerts per minute and ATDS-to-buzzer/speaker response latency printed in the console.
