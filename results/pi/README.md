# Raspberry Pi 5 Benchmark Outputs

Run on the physical Raspberry Pi 5 to populate this directory:

```bash
python scripts/benchmark_efficiency.py --config configs/pi.yaml --output-dir results/pi --image assets/sample_frame.jpg
```

Expected artifacts:
- `metrics/efficiency_profile.json` (CPU specs, per-stage latency, FPS, peak RSS memory, `vcgencmd measure_temp`, `vcgencmd get_throttled`)
- `tables/efficiency_benchmark.csv` & `.tex`
- `plots/latency_and_fps.png` & `.pdf`
