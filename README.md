# Adaptive Lightweight Temporal Driver Drowsiness Detection (Reproducible Research Codebase)

Reproducible revision of *"An Adaptive Lightweight Temporal Framework for Real-Time Driver Drowsiness Detection Using Facial Landmark Dynamics"* (`MediaPipe Face Mesh (468 landmarks) → 21-Dim Features → 2-Layer GRU (64-dim) → XGBoost → ATDS`).

---

## Repository Structure

```text
Driver-Drowsiness-ML-v2/
├── assets/
│   └── face_landmarker.task        # MediaPipe FaceLandmarker TFLite bundle
├── configs/
│   └── default.yaml                # Single source of truth for splits, seeds, models, ATDS
├── docs/
│   ├── architecture_and_novelty.md # Novelty justification & math continuity (R3.1, R4.5)
│   ├── features.md                 # Exact LaTeX formulas for all 21 features (R3.2)
│   └── revision_mapping.md         # Reviewer comment -> code/experiment/result mapping
├── scripts/
│   ├── prepare_data.py             # Stage 1: Subject-disjoint split, 900-frame budget, leakage audit
│   ├── extract_features.py         # Stage 2: 468 landmarks -> 21-dim features + 22-node graph
│   ├── train_models.py             # Stage 3: 7 models (3 seeds), 27-config grid, SHAP, 4-fold LOSO
│   ├── run_atds_sensitivity.py     # Stage 4: ATDS parameter sweeps & heatmaps
│   ├── evaluate_all.py             # Stage 5: ROC, confusion matrices, bootstrap CIs, robustness
│   ├── benchmark_efficiency.py     # Stage 6: CPU per-stage latency, memory, model size, FPS
│   ├── demo_webcam.py              # Stage 7a: Real-time webcam inference with ATDS/FPS overlay
│   ├── demo_video.py               # Stage 7b: Video-file / NTHU-DDD clip inference & MP4 export
│   ├── make_all.ps1                # End-to-end Windows PowerShell reproduction script
│   └── make_all.sh                 # End-to-end Linux/macOS reproduction script
├── src/
│   ├── atds.py                     # Causal ATDS smoothing, threshold, persistence, cooldown
│   ├── data_prep.py                # NTHU-DDD ingestion, temporal segmentation, contiguous sampling
│   ├── dataset_windows.py          # Leakage-safe sliding window & StandardScaler builder
│   ├── features.py                 # 21-dim biomechanical feature state + no-face policy
│   ├── landmarks.py                # MediaPipe Tasks/Solutions landmark extractor
│   ├── leakage_check.py            # Automated subject/clip/label/gap leakage audit
│   ├── metrics.py                  # Precision/recall/specificity/F1/AUC + block bootstrap + LaTeX
│   ├── realtime_inference.py       # Shared CPU inference runner for webcam & video demos
│   ├── utils.py                    # YAML loader, deterministic seeds, hardware metadata
│   └── models/
│       └── sequence_models.py      # GRU+XGBoost, Plain GRU, LSTM, 1D-TCN, Stats-XGB, ST-GCN, Transformer
├── tests/                          # Pytest unit tests (leakage, 21-dim features, ATDS)
├── results/                        # Generated CSVs, LaTeX tables, JSON metrics, PDF/PNG plots, MP4 demo
└── requirements.txt
```

---

## Environment & Hardware Notes

- **Dataset**: Kaggle `ikhlaselhamly/nthu-ddd` (`18,000` `640×480` RGB frames across `4` subjects: `001, 002, 005, 006`).
  - Primary split: `train = [001, 002]` (`885` frames across `16` contiguous same-label runs), `val = [006]` (`1,842` frames), `test = [005]` (`5,953` frames).
  - Full cross-subject generalization is additionally evaluated via **4-fold Leave-One-Subject-Out (LOSO)** across all `4` drivers.
  - **TODO (Optional Secondary Dataset)**: Driver Monitoring Dataset (DMD) requires manual access approval and was not present locally; only `NTHU-DDD` is evaluated as naturalistic driving data here, while MRL Eye results from `../Driver-Drowsiness-ML` are cross-checked strictly for the auxiliary eye-state CNN component (`results/metrics/mrl_eye_crosscheck.json`).
- **Training Hardware**: All models were trained on CPU (`Intel64 Family 6 Model 140 Stepping 1`, `4` physical / `8` logical cores, `7.73 GB` RAM, `Windows 11`, `PyTorch 2.13.0+cpu`, no CUDA GPU).

---

## Reproducing Every Stage (One Command Per Stage)

```powershell
pip install -r requirements.txt

# Stage 1: Subject-disjoint splits, ~900-frame contiguous sampling, leakage audit
python scripts/prepare_data.py

# Stage 2: Extract 468 MediaPipe landmarks, 21-dim features, and 22-node ST-GCN graphs
python scripts/extract_features.py --workers 4

# Stage 3: Train 7 models x 3 seeds, 27-config grid search, feature ablation + SHAP, 4-fold LOSO
python scripts/train_models.py

# Stage 4: ATDS parameter sensitivity analysis & heatmaps
python scripts/run_atds_sensitivity.py

# Stage 5: ROC curves, confusion matrices, block-bootstrap significance, real & synthetic robustness
python scripts/evaluate_all.py

# Stage 6: Reproducible CPU latency, RAM, model size, and FPS profiling
python scripts/benchmark_efficiency.py

# Stage 7: Generate sample annotated demo video & run unit tests
python scripts/demo_video.py --output results/demo_output.mp4 --max-frames 240
python -m pytest tests/ -v
```

Or run the entire pipeline end-to-end:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/make_all.ps1
```

### Live Webcam Demo

```powershell
python scripts/demo_webcam.py --camera 0 --output results/webcam_demo.mp4
```

### Video-File Inference Demo

```powershell
python scripts/demo_video.py --input path/to/driving_video.mp4 --output results/demo_output.mp4
```
