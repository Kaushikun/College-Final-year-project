# Architecture, Novelty, and Mathematical Continuity

This document addresses **Reviewer 3 (R3.1)** and **Reviewer 4 (R4.2, R4.5)** by explicitly establishing the scientific contribution of the proposed **MediaPipe → 2-Layer GRU → XGBoost → ATDS** framework and linking the architectural components directly to their mathematical formulations.

---

## 1. Scientific Positioning & Novelty

Prior driver drowsiness detectors fall into three paradigms:
1. **Static geometric thresholds** (EAR/MAR/PERCLOS): fast on CPU, but brittle to inter-subject anatomy, eyewear glare, and transient head motion.
2. **End-to-end 2D/3D CNNs or Vision Transformers**: high spatial capacity, but require GPUs or heavy quantization and conflate background lighting/identity with fatigue cues.
3. **Pure recurrent networks (GRU/LSTM) with linear/softmax heads**: model temporal state transitions well, but rely on a single hyperplane in latent space $\mathbf{h}_T \in \mathbb{R}^{64}$ and can misclassify sharp non-linear physiological interactions (e.g., high $\text{MAR}$ yawning paired with normal $\text{EAR}$ vs. microsleep with low $\text{EAR}$ and negative $\theta_{\text{pitch}}$).

### Why Hybrid 2-Layer GRU + XGBoost?
Our pipeline decouples **temporal sequence representation** from **non-linear multi-threshold decision partitioning**:
- **Stage A (21-Dim Anatomical Dynamics)**: Converts 468 MediaPipe 3D landmarks into a compact, identity-invariant 21-dimensional biomechanical state vector $\mathbf{x}_t \in \mathbb{R}^{21}$ (see [docs/features.md](features.md)).
- **Stage B (2-Layer GRU Temporal Encoder)**: Processes a 30-frame window $\mathbf{X}_t = [\tilde{\mathbf{x}}_{t-29}, \dots, \tilde{\mathbf{x}}_t] \in \mathbb{R}^{30 \times 21}$ via gated recurrent updates to summarize multi-second trajectory dynamics into a 64-dimensional latent vector $\mathbf{h}_t^{(2)} \in \mathbb{R}^{64}$.
- **Stage C (Residual Concatenation + XGBoost Decision Head)**: Concatenates the learned temporal summary $\mathbf{h}_t^{(2)}$ with the instantaneous scaled frame state $\tilde{\mathbf{x}}_t$ and window mean $\bar{\mathbf{x}}_t$ to form $\mathbf{z}_t = [\mathbf{h}_t^{(2)} \parallel \tilde{\mathbf{x}}_t \parallel \bar{\mathbf{x}}_t] \in \mathbb{R}^{106}$. Gradient-boosted decision trees (`XGBoost`) learn orthogonal axis-aligned splits across both trajectory embeddings and instantaneous physiological cues, yielding calibrated probabilities $D_t = P(\text{drowsy} \mid \mathbf{z}_t)$ without sacrificing CPU throughput.
- **Stage D (Adaptive Temporal Drowsiness Score, ATDS)**: Converts per-window probabilities $D_t$ into a causally smoothed, hysteresis-guarded alert state.

---

## 2. Smooth Architectural-to-Mathematical Formulation

### 2.1 From Landmark Dynamics to Latent State ($\mathbf{X}_t \mapsto \mathbf{h}_t^{(2)}$)
At each step $\tau \in \{t - W + 1, \dots, t\}$ ($W = 30$), standardized input $\tilde{\mathbf{x}}_\tau \in \mathbb{R}^{21}$ updates each GRU layer $l \in \{1, 2\}$ via:
$$\mathbf{r}_\tau^{(l)} = \sigma\!\left(\mathbf{W}_r^{(l)} \mathbf{u}_\tau^{(l)} + \mathbf{U}_r^{(l)} \mathbf{h}_{\tau-1}^{(l)} + \mathbf{b}_r^{(l)}\right)$$
$$\mathbf{z}_\tau^{(l)} = \sigma\!\left(\mathbf{W}_z^{(l)} \mathbf{u}_\tau^{(l)} + \mathbf{U}_z^{(l)} \mathbf{h}_{\tau-1}^{(l)} + \mathbf{b}_z^{(l)}\right)$$
$$\tilde{\mathbf{h}}_\tau^{(l)} = \tanh\!\left(\mathbf{W}_h^{(l)} \mathbf{u}_\tau^{(l)} + \mathbf{U}_h^{(l)} (\mathbf{r}_\tau^{(l)} \odot \mathbf{h}_{\tau-1}^{(l)}) + \mathbf{b}_h^{(l)}\right)$$
$$\mathbf{h}_\tau^{(l)} = (1 - \mathbf{z}_\tau^{(l)}) \odot \mathbf{h}_{\tau-1}^{(l)} + \mathbf{z}_\tau^{(l)} \odot \tilde{\mathbf{h}}_\tau^{(l)}$$
where $\mathbf{u}_\tau^{(1)} = \tilde{\mathbf{x}}_\tau$ and $\mathbf{u}_\tau^{(2)} = \text{Dropout}_{0.2}(\mathbf{h}_\tau^{(1)})$. Taking the final hidden state $\mathbf{h}_t^{(2)} \in \mathbb{R}^{64}$ preserves both short-term blink edges and multi-second fatigue drift.

### 2.2 From Latent-Instantaneous Fusion to Probability ($\mathbf{z}_t \mapsto D_t$)
Forming $\mathbf{z}_t = [\mathbf{h}_t^{(2)} \parallel \tilde{\mathbf{x}}_t \parallel \bar{\mathbf{x}}_t] \in \mathbb{R}^{106}$ allows the regularized boosted trees $\{f_m\}_{m=1}^M$ to combine slow temporal context with exact instantaneous measurements (such as sudden microsleep closure):
$$\hat{y}_t = \sum_{m=1}^M f_m(\mathbf{z}_t), \qquad D_t = \frac{1}{1 + \exp(-\hat{y}_t)} \in (0, 1).$$

### 2.3 From Instantaneous Probability to Causal Alert ($D_t \mapsto \text{Alert}_t$)
To prevent transient blink or head-turn spikes from triggering spurious alarms, ATDS applies causal exponential smoothing followed by persistence and cooldown gating:
$$D^*_t = \alpha D_t + (1 - \alpha) D^*_{t-1}, \qquad D^*_0 = 0$$
A sustained drowsiness state is confirmed at time $t$ iff $D^*_\tau \ge \tau_{\text{ATDS}}$ continuously over $[t - T_{\text{sust}}, t]$. An audible/visual alert fires when confirmed drowsiness occurs and $(t - t_{\text{last\_alert}}) \ge T_{\text{cool}}$ (default $\alpha = 0.35$, $\tau_{\text{ATDS}} = 0.60$, $T_{\text{sust}} = 1.5\text{ s}$, $T_{\text{cool}} = 6.0\text{ s}$).
