# Revised Manuscript Sections (Ready for Paper ID 1675)

These proofread sections address **R4.5** (smooth transitions between architectural descriptions and mathematical formulations) and incorporate all corrected, verified numbers from `Driver-Drowsiness-ML-v2/`.

---

## Abstract (Revised)

Real-time driver drowsiness detection requires balancing temporal sensitivity with strict CPU compute budgets on commodity in-cabin hardware. We present a lightweight, causal facial-landmark dynamics pipeline integrating MediaPipe 468-point facial landmark extraction, a 21-dimensional biomechanical feature representation, temporal sequence classification, and an Adaptive Temporal Drowsiness Score (ATDS) with persistence and cooldown gating. Unlike prior work that reported eye-state accuracy on the MRL Eye Dataset (`90.28%`, `22/8/7` subject split) alongside synthetic temporal trajectories, we conduct a complete subject-disjoint evaluation on naturalistic driving sequences from `NTHU-DDD` (`18,000` frames across 4 subjects). Under 4-fold Leave-One-Subject-Out (LOSO) cross-validation, the 2-layer GRU + XGBoost hybrid achieves `0.8377 ± 0.0567` ROC-AUC, `0.6908 ± 0.0936` F1, and `0.7560 ± 0.2301` specificity, outperforming Plain GRU (`0.7828` AUC), LSTM (`0.7964` AUC), 1D-TCN (`0.7898` AUC), a 22-node ST-GCN (`0.7667` AUC), and a Temporal Transformer (`0.8346` AUC), while a non-recurrent Window-Statistics XGBoost baseline reaches `0.8773 ± 0.0641` AUC—demonstrating that carefully engineered temporal summary features remain highly competitive on small-subject datasets. Reproducible CPU profiling (`4`-core Intel CPU, `435.2 MB` peak RSS) measures **`106.60 FPS`** (`9.38 ms/frame`) for downstream temporal inference + ATDS alone and **`22.71 FPS`** (`44.03 ms/frame`) end-to-end including MediaPipe FaceLandmarker (`32.02 ms/frame`), retracting our earlier `190 FPS` claim.

---

## Methodology-to-Math Transition Paragraph (R4.5)

> To bridge raw spatial geometry with sequential decision making, each frame $I_t$ is first mapped by MediaPipe FaceLandmarker into 468 normalized 3D facial coordinates $\tilde{\mathbf{p}}_i(t)$, from which we compute a 21-dimensional biomechanical state vector $\mathbf{x}_t \in \mathbb{R}^{21}$ capturing bilateral eye aperture ($\text{EAR}_L, \text{EAR}_R, \overline{\text{EAR}}$), rolling eye closure ($\text{PERCLOS}$), blink cadence and duration, mouth opening ($\text{MAR}$, yawn indicator), 3D `solvePnP` head orientation ($\theta_{\text{pitch}}, \theta_{\text{yaw}}, \theta_{\text{roll}}$), their $\Delta t$-normalized temporal velocities, and inter-ocular-normalized landmark displacement statistics. Because single-frame vectors cannot distinguish an alert blink from prolonged microsleep, trailing standardized vectors $\tilde{\mathbf{x}}_\tau$ are grouped strictly within contiguous same-subject, same-clip runs into 30-frame windows $\mathbf{X}_t \in \mathbb{R}^{30 \times 21}$. A 2-layer GRU then compresses $\mathbf{X}_t$ into a 64-dimensional latent trajectory embedding $\hat{\mathbf{h}}_t^{(2)}$, which is concatenated with the instantaneous frame state $\tilde{\mathbf{x}}_t$ and window mean $\bar{\mathbf{x}}_t$ to form $\mathbf{z}_t \in \mathbb{R}^{106}$ for regularized XGBoost scoring ($D_t \in (0, 1)$). Finally, to suppress transient frame-level noise in continuous streams, ATDS filters $D_t$ through an exponential moving average $D^*_t = \alpha D_t + (1 - \alpha)D^*_{t-1}$ and requires $D^*_t \ge \tau_{\text{ATDS}}$ over a sustained duration $T_{\text{sust}}$ before issuing an alert subject to cooldown $T_{\text{cool}}$.

---

## Limitations & Scope Boundaries (Revised)

1. **Dataset Size & Missing DMD**: The public Kaggle `ikhlaselhamly/nthu-ddd` distribution contains `4` subjects (`001, 002, 005, 006`) rather than the full `36`-subject NTHU-DDD archive or the Vicomtech DMD dataset (both require institutional access approval). Under the 2-subject (~900-frame) training budget, inter-subject baseline shift limits held-out specificity on Subject `005` compared to 4-fold LOSO (`3` training drivers).
2. **Baseline Competitiveness**: On this 4-subject dataset, `Window-Stats XGBoost` outperforms `GRU+XGBoost` in accuracy and ROC-AUC, showing that recurrent latent representations require broader multi-driver diversity to surpass explicit summary statistics.
3. **MRL Eye Scope**: The `90.28%` MRL Eye result (`22/8/7` split, `CPU`, `10` epochs, `batch_size=256`, `23,812` parameters) validates only the auxiliary eye-crop classifier, not temporal driver drowsiness.
4. **Throughput Clarification**: End-to-end CPU throughput is `22.71 FPS` (`44.03 ms/frame`), bottlenecked by MediaPipe FaceLandmarker (`32.02 ms/frame`), while the downstream GRU+XGBoost+ATDS pipeline runs at `106.60 FPS` (`9.38 ms/frame`).
