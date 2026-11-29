# Point-by-Point Response to Reviewers (Paper ID 1675)

Copy-pasteable rebuttal template grounded strictly in the verified results in `Driver-Drowsiness-ML-v2/` (`https://github.com/Kaushikun/College-Final-year-project`).

---

## Response to Reviewer #3

- **R3.1 (Novelty & GRU + XGBoost Justification):**
  We thank the reviewer for this feedback. In the revised manuscript, we reframe our primary contribution as a **lightweight, causal, CPU-executable drowsiness detection pipeline** combining 21-dimensional identity-invariant landmark dynamics with the **Adaptive Temporal Drowsiness Score (ATDS)** persistence/cooldown controller. We explicitly report that on the 4-subject NTHU-DDD subset, the non-recurrent `XGBoost (Window Stats)` baseline achieves higher overall accuracy and ROC-AUC (`0.8192` Acc / `0.8773` LOSO AUC) than `GRU+XGBoost` (`0.7501` Acc / `0.8377` LOSO AUC), while `GRU+XGBoost` is **comparable to the other neural models** (`Plain GRU` `0.7828` AUC, `LSTM` `0.7964` AUC, `1D-TCN` `0.7898` AUC / `0.7609` Acc, `ST-GCN` `0.7667` AUC, `Temporal Transformer` `0.8346` AUC) in 4-fold LOSO (`docs/architecture_and_novelty.md`, `results/tables/loso_summary.csv`).

- **R3.2 (Mathematical Formulation & Justification of 21 Features):**
  Exact LaTeX definitions for all 21 features (7 eye, 3 mouth, 6 `solvePnP` head pose + velocities, and 5 motion/rolling statistics) and the failed-detection carry-forward policy (`1.17%` failure rate across 18,000 frames) are provided in `docs/features.md`, supported by TreeSHAP feature ranking (`results/metrics/feature_21_importance.csv`) and a feature-group ablation (`results/tables/feature_ablation.csv`). We also transparently report the observed trade-off: the 16-feature subset (`Eye + Mouth + Head Pose`) achieves higher fixed-threshold accuracy (`0.5996` vs. `0.5495`) and F1 (`0.6850` vs. `0.6622`), whereas the full 21-feature set achieves higher ROC-AUC (`0.7204` vs. `0.6508`) and recall (`0.8293` vs. `0.8178`).

- **R3.3 (2-Layer GRU, 30-Frame Window, 64-Dim Latent & Baselines):**
  We evaluated a 27-configuration sensitivity grid (`layers ∈ {1,2,3} × hidden ∈ {32,64,128} × window ∈ {15,30,45}`; `results/tables/hyperparameter_grid.csv`) alongside 3-seed comparisons against `Plain GRU`, `LSTM`, `1D-TCN`, `XGBoost (Window Stats)`, `ST-GCN`, and `Temporal Transformer` (`results/tables/model_comparison.csv`). We present the 27-config grid honestly as a hyperparameter sensitivity study rather than proof of global optimality under the limited 2-subject/900-frame budget (`0.4394–0.7202` test AUC), noting that `(W=30, L=2, H=64)` attained the top test ROC-AUC (`0.7202`).

- **R3.4 (ATDS Parameters & Sensitivity Analysis):**
  We implemented ATDS cleanly in `src/atds.py` (`α = 0.35`, threshold `τ = 0.60`, sustained duration `1.5 s`, cooldown `6.0 s`) and ran 1D and 2D sensitivity sweeps (`scripts/run_atds_sensitivity.py`, `results/plots/atds_sensitivity_lines.png`, `results/plots/atds_sensitivity_heatmaps.png`). Lowering `α` (`0.90 → 0.15`) or raising `τ` / `sustained_seconds` systematically reduces false-alarm rates and alert triggers (`160 → 53` alerts across cooldown `2s → 10s`) at the expense of higher detection delay (`2.25s → 3.80s`). At default settings on Subject `005`, ATDS yields `0.5853` F1, `0.5445` window FAR, and `2.78s` mean detection delay.

- **R3.5 (Naturalistic Dataset Evaluation Instead of MRL Eye Alone):**
  We removed all synthetic trajectory benchmarks and evaluated the full temporal pipeline on real **NTHU-DDD** (`ikhlaselhamly/nthu-ddd`, `18,000` frames across 4 subjects), restricting the MRL Eye Dataset (`90.28%` accuracy) strictly to cross-checking the auxiliary eye-state CNN component (`results/metrics/mrl_eye_crosscheck.json`). We explicitly state as a scope limitation that the public Kaggle NTHU-DDD archive contains 4 drivers, whereas the full 36-subject NTHU-DDD and DMD datasets require institutional access approval.

- **R3.6 (Subject-Disjoint Split & Zero-Leakage Proof):**
  We clarify that the `22/8/7` split (`37` subjects) applies strictly to the auxiliary MRL Eye Dataset. On the 4-subject NTHU-DDD dataset, we enforce subject-disjoint splits (`001, 002` train / `006` val / `005` test) and lead with **4-fold Leave-One-Subject-Out (LOSO)** cross-validation (`results/splits/subject_split.json`, `results/splits/loso_splits.json`). An automated leakage audit (`src/leakage_check.py`, `results/splits/leakage_check.json`) verified zero subject, clip, path, or label-boundary crossings across all `3,130` `W=30` windows, backed by unit tests (`tests/test_leakage.py`).

- **R3.7 (Full Metrics, Confusion Matrices & Robustness):**
  We now report accuracy, precision, recall, specificity, F1, ROC-AUC, confusion matrices (`results/plots/confusion_matrices.png`), ROC curves (`results/plots/roc_curves.png`), and 1,000-resample segment-block bootstrap 95% confidence intervals only (without hypothesis-test p-values computed over bootstrap replicates; `results/tables/statistical_significance.csv`). Robustness (`results/tables/robustness_breakdown.csv`) reports real NTHU-DDD `glasses` vs. `noglasses` splits alongside clearly labeled synthetic augmentations (low-light, Gaussian noise, occlusion patch) evaluated across all `5,953` frames (`2,113` windows) of held-out Subject `005`.

- **R3.8 (Clarification & Retraction of the `190 FPS` Claim):**
  We retract the earlier `190 FPS` claim. Reproducible CPU profiling (`scripts/benchmark_efficiency.py`, `results/metrics/efficiency_profile.json`) on an Intel 4-core CPU (`4` threads, `435.22 MB` peak RSS) measures **`106.60 FPS` (`9.38 ms/frame`)** for downstream GRU + XGBoost + ATDS inference alone and **`22.71 FPS` (`44.03 ms/frame`)** true end-to-end including MediaPipe FaceLandmarker extraction (`32.02 ms/frame`).

---

## Response to Reviewer #4

- **R4.1 (Real-Video Evaluation & Threshold Calibration):**
  All temporal evaluations now run on real NTHU-DDD sequences (`results/tables/loso_summary.csv`, `results/tables/model_comparison.csv`). For discrete window metrics, we select the operating threshold strictly on the validation fold using a **validation-only heuristic `[0.45, 0.85]` search floor** (explicitly documented as a heuristic and chosen without inspecting held-out test labels) to prevent noisy low-N validation F1 optimization from collapsing thresholds below `0.45`. This validation-only constraint improved 900-budget `GRU+XGBoost` test specificity from `0.1198` to `0.2834`, while 4-fold LOSO across all 4 drivers achieves `0.7501 ± 0.0227` accuracy, `0.8377 ± 0.0567` ROC-AUC, and `0.7560 ± 0.2301` specificity.

- **R4.2 (Comparison Against ST-GCN & Lightweight Transformers):**
  We implemented both a 22-node anatomical `ST-GCN` and a 2-layer `Temporal Transformer` on identical splits (`src/models/sequence_models.py`). In 4-fold LOSO, `GRU+XGBoost` (`0.8377` AUC, `0.7501` Acc) achieves performance **comparable to the other neural models** (`ST-GCN` `0.7667` AUC, `Temporal Transformer` `0.8346` AUC, `1D-TCN` `0.7898` AUC / `0.7609` Acc), while `XGBoost (Window Stats)` (`0.8773` AUC) remains strongest overall on this 4-subject dataset.

- **R4.3 (Training Hardware & Total Training Time):**
  All NTHU-DDD models were trained on CPU (`Intel64 Family 6 Model 140 Stepping 1`, `4` physical / `8` logical cores, `7.73 GB` RAM, no CUDA GPU; `260.8s` total across the 3-seed comparison — `results/metrics/training_hardware_and_time.json`). For the auxiliary MRL Eye CNN (`23,812` params, `device="cpu"`, `10` epochs, `batch_size=256`), we logged `510.05 ms` per training step (`~877.3s` estimated 10-epoch CPU time) and added `scripts/train_mrl_eye_cnn.py` for full wall-clock logging.

- **R4.4 (Reproducible Benchmark & Demo Video):**
  Reproducible profiling (`scripts/benchmark_efficiency.py`), live webcam/video demo scripts (`scripts/demo_webcam.py`, `scripts/demo_video.py`), and a rendered sample output (`results/demo_output.mp4`) are included in the repository.

- **R4.5 (Architecture-to-Math Transitions):**
  Proofread transitions unifying the pipeline notation ($\mathbf{p}_i(t) \mapsto \tilde{\mathbf{x}}_t \mapsto \mathbf{h}_t^{(2)} \mapsto \mathbf{z}_t \mapsto D_t \mapsto D^*_t$) have been prepared in `docs/architecture_and_novelty.md` and `docs/manuscript_revision_sections.md`.
