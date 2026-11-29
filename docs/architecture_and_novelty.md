# Architecture, Novelty Framing, and Mathematical Continuity

This document addresses **Reviewer 3 (R3.1)** and **Reviewer 4 (R4.2, R4.5)** by reframing the contribution honestly in light of our empirical benchmarks and providing smooth transitions between architectural components and their mathematical equations.

---

## 1. Honest Scientific Positioning & Reframed Contribution

Prior driver drowsiness pipelines suffer from two practical gaps: (i) raw-frame CNNs/ViTs require GPU acceleration or heavy quantization and entangle background appearance with fatigue cues, and (ii) single-frame landmark thresholds (EAR/MAR) trigger frequent false alarms on transient blinks and head turns.

Rather than claiming that a GRU encoder outperforms all tree-based or transformer baselines on small-subject datasets, **we position our contribution as a lightweight, purely CPU-runnable, causal drowsiness pipeline** combining:
1. **Identity-invariant 21-dim landmark dynamics** extracted from 468 MediaPipe Face Mesh landmarks (`2.63 ms/frame` on CPU),
2. **A causal temporal scoring stage** (comparing a 2-layer GRU + regularized XGBoost head against Window-Stats XGBoost, Plain GRU, LSTM, 1D-TCN, 22-node ST-GCN, and Temporal Transformer on identical subject-disjoint splits), and
3. **The Adaptive Temporal Drowsiness Score (ATDS)** — a stateful exponential smoothing, persistence, and alert-cooldown controller (`0.072 ms/frame`) that converts frame/window probabilities into hysteresis-guarded driver alerts.

### Empirical Trade-Off Found in Benchmarking
Our controlled subject-disjoint evaluation on `NTHU-DDD` demonstrates an important, honest empirical finding:
- On **4-fold Leave-One-Subject-Out (LOSO)** cross-validation across all 4 drivers (`001, 002, 005, 006`), `GRU+XGBoost` achieves **`0.8377 ± 0.0567` ROC-AUC** and **`0.6908 ± 0.0936` F1** (`0.7501` Acc, `0.7560` Specificity), **comparable to the other neural models** (`Plain GRU` `0.7828` AUC, `LSTM` `0.7964` AUC, `1D-TCN` `0.7898` AUC / `0.7609` Acc, `ST-GCN` `0.7667` AUC, and `Temporal Transformer` `0.8346` AUC).
- However, **`XGBoost (Window Stats)`** (using summary statistics over the 21 engineered features without a GRU) achieves **`0.8773 ± 0.0641` LOSO ROC-AUC** (and `0.8518 ± 0.0032` AUC under the 900-frame/2-subject training budget), outperforming the `GRU+XGBoost` hybrid in overall accuracy and AUC on this 4-subject dataset. Accordingly, we do **not** claim that the GRU is the sole source of predictive gain; instead, the primary practical contribution is the end-to-end CPU-friendly landmark-to-ATDS pipeline, where `Window-Stats XGBoost` and `GRU+XGBoost` represent fast interchangeable back-end scorers (`1.14 ms` vs. `6.88 ms` classifier inference).

---

## 2. Smooth Architectural-to-Mathematical Formulation

### 2.1 From 468 Facial Landmarks to 21-Dim Dynamics ($\mathbf{p}_i(t) \mapsto \tilde{\mathbf{x}}_t$)
For each RGB frame $I_t$ at timestamp $t$, MediaPipe FaceLandmarker outputs 468 normalized coordinates $\tilde{\mathbf{p}}_i(t) \in [0, 1]^2 \times \mathbb{R}$, scaled to pixel coordinates $\mathbf{p}_i(t) = (W \tilde{x}_i, H \tilde{y}_i)$. As detailed in [docs/features.md](features.md), geometric ratios ($\text{EAR}_L, \text{EAR}_R, \overline{\text{EAR}}, \text{MAR}$), rolling closure counts ($\text{PERCLOS}$, blink rate/duration), `solvePnP` head Euler angles $(\theta_{\text{pitch}}, \theta_{\text{yaw}}, \theta_{\text{roll}})$, $\Delta t$-normalized velocities, and IOD-normalized landmark displacement statistics form the 21-dimensional vector $\mathbf{x}_t \in \mathbb{R}^{21}$. Standardization $\tilde{\mathbf{x}}_t = (\mathbf{x}_t - \boldsymbol{\mu}_{\text{train}}) \oslash \boldsymbol{\sigma}_{\text{train}}$ is fit strictly on the training split to prevent leakage.

### 2.2 From Standardized Sequence Windows to Latent State ($\mathbf{X}_t \mapsto \mathbf{h}_t^{(2)}$)
A sliding window $\mathbf{X}_t = [\tilde{\mathbf{x}}_{t-W+1}, \dots, \tilde{\mathbf{x}}_t] \in \mathbb{R}^{W \times 21}$ ($W = 30$) is processed sequentially by a 2-layer GRU ($d_h = 64$, dropout $0.25$ between layers). At step $\tau$, layer $l \in \{1, 2\}$ updates its hidden state via reset gate $\mathbf{r}_\tau^{(l)}$ and update gate $\mathbf{z}_\tau^{(l)}$:
$$\mathbf{r}_\tau^{(l)} = \sigma\!\left(\mathbf{W}_r^{(l)} \mathbf{u}_\tau^{(l)} + \mathbf{U}_r^{(l)} \mathbf{h}_{\tau-1}^{(l)} + \mathbf{b}_r^{(l)}\right), \qquad \mathbf{z}_\tau^{(l)} = \sigma\!\left(\mathbf{W}_z^{(l)} \mathbf{u}_\tau^{(l)} + \mathbf{U}_z^{(l)} \mathbf{h}_{\tau-1}^{(l)} + \mathbf{b}_z^{(l)}\right)$$
$$\tilde{\mathbf{h}}_\tau^{(l)} = \tanh\!\left(\mathbf{W}_h^{(l)} \mathbf{u}_\tau^{(l)} + \mathbf{U}_h^{(l)} (\mathbf{r}_\tau^{(l)} \odot \mathbf{h}_{\tau-1}^{(l)}) + \mathbf{b}_h^{(l)}\right), \qquad \mathbf{h}_\tau^{(l)} = (1 - \mathbf{z}_\tau^{(l)}) \odot \mathbf{h}_{\tau-1}^{(l)} + \mathbf{z}_\tau^{(l)} \odot \tilde{\mathbf{h}}_\tau^{(l)}$$
followed by layer normalization $\hat{\mathbf{h}}_t^{(2)} = \text{LayerNorm}(\mathbf{h}_t^{(2)}) \in \mathbb{R}^{64}$.

### 2.3 From Trajectory & Instantaneous Features to Probability ($\mathbf{z}_t \mapsto D_t$)
Concatenating the GRU latent summary $\hat{\mathbf{h}}_t^{(2)}$ with the current frame $\tilde{\mathbf{x}}_t$ and window mean $\bar{\mathbf{x}}_t = \frac{1}{W}\sum_{\tau} \tilde{\mathbf{x}}_\tau$ forms $\mathbf{z}_t = [\hat{\mathbf{h}}_t^{(2)} \parallel \tilde{\mathbf{x}}_t \parallel \bar{\mathbf{x}}_t] \in \mathbb{R}^{106}$ (whereas the `Window-Stats XGBoost` baseline forms $[\bar{\mathbf{x}}_t \parallel \mathbf{s}_t \parallel \min_t \parallel \max_t \parallel (\tilde{\mathbf{x}}_t - \tilde{\mathbf{x}}_{t-W+1})] \in \mathbb{R}^{105}$ directly without recurrent layers). An ensemble of regularized gradient-boosted trees $\{f_m\}_{m=1}^M$ yields instantaneous drowsiness probability:
$$D_t = \frac{1}{1 + \exp\!\left(-\sum_{m=1}^M f_m(\mathbf{z}_t)\right)} \in (0, 1).$$

**Validation-Only Threshold Calibration Heuristic (`[0.45, 0.85]` Floor):** Binary operating thresholds $\tau_{\text{cls}}$ are selected strictly on the validation split (never inspecting test labels) by maximizing validation F1 over the constrained interval $[0.45, 0.85]$ rather than $(0, 1)$. On small validation cohorts (e.g., a single validation driver), unconstrained validation F1 maximization frequently collapses $\tau_{\text{cls}}$ below $0.30$ due to inter-subject probability bias, causing high false-alarm rates at deployment. Enforcing the validation-only $[0.45, 0.85]$ heuristic floor prevents degenerate threshold collapse while preserving unbiased held-out evaluation (e.g., raising 900-budget `GRU+XGBoost` held-out specificity from `0.1198` to `0.2834`, while 4-fold LOSO achieves `0.7560 ± 0.2301` specificity).

### 2.4 From Instantaneous Probability to Causal Alert ($D_t \mapsto \text{Alert}_t$)
To prevent transient blinks or single-window noise spikes from triggering false alarms, ATDS applies causal exponential smoothing followed by persistence and cooldown gating:
$$D^*_t = \alpha D_t + (1 - \alpha) D^*_{t-1}, \qquad D^*_0 = 0$$
A sustained drowsiness state is confirmed at time $t$ iff $D^*_\tau \ge \tau_{\text{ATDS}}$ continuously for $\Delta t \ge T_{\text{sust}}$; an alert triggers when confirmed drowsiness occurs and $(t - t_{\text{last\_alert}}) \ge T_{\text{cool}}$ (default $\alpha = 0.35$, $\tau_{\text{ATDS}} = 0.60$, $T_{\text{sust}} = 1.5\text{ s}$, $T_{\text{cool}} = 6.0\text{ s}$).
