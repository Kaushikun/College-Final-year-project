$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

python scripts/prepare_data.py
python scripts/extract_features.py --workers 4
python scripts/train_models.py
python scripts/run_atds_sensitivity.py
python scripts/evaluate_all.py --workers 4
python scripts/benchmark_efficiency.py
python scripts/demo_video.py --output results/demo_output.mp4 --max-frames 240
python -m pytest tests/ -v
