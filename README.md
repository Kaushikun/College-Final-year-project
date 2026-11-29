# Adaptive Lightweight Temporal Driver Drowsiness Detection (Reproducible Research Codebase)

Reproducible revision codebase for *"An Adaptive Lightweight Temporal Framework for Real-Time Driver Drowsiness Detection Using Facial Landmark Dynamics"* (`MediaPipe FaceLandmarker (468 landmarks) → 21-Dim Features → Temporal Classifier → ATDS`).

---

## Key Empirical Findings & Honest Scope Boundaries

- **Primary Naturalistic Evaluation (`NTHU-DDD`, `ikhlaselhamly/nthu-ddd`)**:
  - This public Kaggle dataset contains **4 subjects (`001, 002, 005, 006`)**, `18,000` `640×480` RGB frames (whereas the `22/8/7` 37-subject split belonged to the auxiliary MRL Eye Dataset).
  - **4-Fold Leave-One-Subject-Out (LOSO)** across all 4 drivers (`results/tables/loso_summary.csv`):
    - `GRU+XGBoost`: **`0.7501 ± 0.0227` Accuracy, `0.6908 ± 0.0936` F1, `0.8377 ± 0.0567` ROC-AUC, `0.7560 ± 0.2301` Specificity** — **comparable to the other neural models** (`Plain GRU` `0.7828` AUC, `LSTM` `0.7964` AUC, `1D-TCN` `0.7898` AUC / `0.7609` Acc, `22-node ST-GCN` `0.7667` AUC, and `Temporal Transformer` `0.8346` AUC).
    - **`XGBoost (Window Stats)`** (non-recurrent summary statistics baseline) achieves **`0.8192 ± 0.0726` Accuracy, `0.7520 ± 0.1357` F1, `0.8773 ± 0.0641` ROC-AUC, `0.8938 ± 0.0670` Specificity**, outperforming `GRU+XGBoost` on this 4-subject dataset. Accordingly, the contribution is framed as a **lightweight causal landmark-to-ATDS CPU pipeline**, rather than claiming recurrent layers outperform summary-tree baselines under small-subject data.
  - **900-Frame Contiguous-Run Budget (`train=[001, 002]` 885 frames, `val=[006]`, `test=[005]`)** (`results/tables/model_comparison.csv`): `GRU+XGBoost` achieves `0.5767 ± 0.0357` Acc / `0.6777 ± 0.0134` F1 / `0.6820 ± 0.0565` AUC / `0.2834 ± 0.0997` Specificity (`XGBoost (Window Stats)`: `0.7271` Acc / `0.7855` F1 / `0.8518` AUC / `0.4882` Specificity).
- **Retraction of `190 FPS` Claim (`results/metrics/efficiency_profile.json`)**:
  - On a 4-core Intel CPU (`torch 2.13.0+cpu`, `4` threads, `435.2 MB` peak RSS), **downstream temporal inference + ATDS** runs at **`106.60 FPS`** (`9.38 ms/frame`), while **full end-to-end camera-to-alert throughput** including MediaPipe FaceLandmarker (`32.02 ms/frame`) is **`22.71 FPS`** (`44.03 ms/frame`).
- **Dataset Gaps / TODOs**:
  - Full 36-subject `NTHU-DDD` video archive and Vicomtech `DMD` require institutional access approval and are not locally redistributable (`TODO` for future multi-dataset expansion).
  - `MRL Eye` (`90.28%` accuracy, `22/8/7` subjects, `23,812` params, `CPU`, `10` epochs) is cross-checked strictly for the auxiliary eye-state CNN component ([results/metrics/mrl_eye_crosscheck.json](results/metrics/mrl_eye_crosscheck.json), archived reports & weights in `results/mrl_eye/`); [scripts/train_mrl_eye_cnn.py](scripts/train_mrl_eye_cnn.py) provides hardware/timing-logged retraining when `mrlEyes_2018_01.zip` is supplied.

---

## Repository Structure

```text
Driver-Drowsiness-ML-v2/
├── assets/face_landmarker.task           # MediaPipe FaceLandmarker TFLite bundle
├── configs/default.yaml                  # Central YAML config (splits, seeds, models, ATDS)
├── docs/
│   ├── architecture_and_novelty.md       # Honest novelty framing & math continuity
│   ├── features.md                       # Exact LaTeX formulas + 16-vs-21 ablation trade-off
│   ├── manuscript_revision_sections.md   # Ready-to-use revised paper sections (R4.5)
│   └── revision_mapping.md               # Reviewer comment -> code/experiment/result mapping
├── scripts/
│   ├── prepare_data.py                   # Stage 1: Subject-disjoint split, 900-frame budget, leakage audit
│   ├── extract_features.py               # Stage 2: 468 landmarks -> 21-dim features + 22-node graph
│   ├── train_models.py                   # Stage 3: 7 models (3 seeds), 27-config grid, SHAP, 4-fold LOSO
│   ├── train_mrl_eye_cnn.py              # Auxiliary MRL Eye CNN trainer with CPU/GPU & timing logs
│   ├── run_atds_sensitivity.py           # Stage 4: ATDS parameter sweeps & heatmaps
│   ├── evaluate_all.py                   # Stage 5: ROC, confusion matrices, bootstrap CIs, robustness
│   ├── benchmark_efficiency.py           # Stage 6: CPU per-stage latency, memory, model size, FPS
│   ├── demo_webcam.py                    # Stage 7a: Real-time webcam inference with ATDS/FPS overlay
│   ├── demo_video.py                     # Stage 7b: Video-file / NTHU-DDD clip inference & MP4 export
│   ├── make_all.ps1 / make_all.sh        # End-to-end reproduction scripts
├── src/                                  # Modular package (data_prep, features, atds, models, metrics)
├── tests/                                # Pytest unit tests (leakage, 21-dim features, ATDS)
├── results/                              # CSVs, LaTeX tables, JSON metrics, PDF/PNG plots, MP4 demo
└── requirements.txt
```

---

## Reproducing Every Stage

```powershell
pip install -r requirements.txt

python scripts/prepare_data.py
python scripts/extract_features.py --workers 4
python scripts/train_models.py
python scripts/run_atds_sensitivity.py
python scripts/evaluate_all.py --workers 4
python scripts/benchmark_efficiency.py
python scripts/demo_video.py --output results/demo_output.mp4 --max-frames 240
python -m pytest tests/ -v
```

### Live Webcam & Video Demos

```powershell
python scripts/demo_webcam.py --camera 0 --output results/webcam_demo.mp4
python scripts/demo_video.py --input path\to\driving_video.mp4 --output results\demo_output.mp4 --show
```
