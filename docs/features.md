# Mathematical Formulation of the 21-Dimensional Facial Landmark Feature Representation

Given an input video frame $I_t \in \mathbb{R}^{H \times W \times 3}$ at timestamp $t$ (with inter-frame interval $\Delta t = t - t_{\text{prev}} = \Delta \text{frame\_idx} / f_{\text{nom}}$, $f_{\text{nom}} = 30\text{ Hz}$), MediaPipe Face Mesh predicts 468 normalized 3D landmarks $\tilde{\mathbf{p}}_i(t) = (\tilde{x}_i, \tilde{y}_i, \tilde{z}_i) \in [0, 1]^2 \times \mathbb{R}$. Pixel coordinates are $\mathbf{p}_i(t) = (W \tilde{x}_i, H \tilde{y}_i)$.

---

## 1. Eye Dynamics (7 Features)

Let the 6 anatomical landmarks around each eye be indexed in cyclic order $(\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3, \mathbf{p}_4, \mathbf{p}_5, \mathbf{p}_6)$ corresponding to MediaPipe indices `[362, 385, 387, 263, 373, 380]` (left eye) and `[33, 160, 158, 133, 153, 144]` (right eye).

1. **Left Eye Aspect Ratio ($f_1 = \text{EAR}_L(t)$)** & **Right Eye Aspect Ratio ($f_2 = \text{EAR}_R(t)$)** (Soukupova & Cech, 2016):
   $$\text{EAR}(t) = \frac{\|\mathbf{p}_2 - \mathbf{p}_6\|_2 + \|\mathbf{p}_3 - \mathbf{p}_5\|_2}{2 \|\mathbf{p}_1 - \mathbf{p}_4\|_2}$$
   *Justification*: Scale- and distance-invariant ratio of vertical palpebral aperture to horizontal eye width; drops sharply toward $0$ during blinks and microsleeps. Retaining both $\text{EAR}_L$ and $\text{EAR}_R$ preserves robustness under partial lateral head rotation or asymmetric glasses glare.

2. **Mean Eye Aspect Ratio ($f_3 = \overline{\text{EAR}}(t)$)**:
   $$\overline{\text{EAR}}(t) = \frac{\text{EAR}_L(t) + \text{EAR}_R(t)}{2}$$
   *Justification*: Reduces single-eye landmark jitter for primary closure detection.

3. **Rolling PERCLOS ($f_4 = \text{PERCLOS}(t)$)**:
   Let $c_k = \mathbb{I}[\overline{\text{EAR}}(t_k) < \tau_{\text{EAR}}]$ with $\tau_{\text{EAR}} = 0.21$, and let $\mathcal{W}_P(t) = \{k : t - W_P \le t_k \le t\}$ with $W_P = 10\text{ s}$:
   $$\text{PERCLOS}(t) = \frac{1}{|\mathcal{W}_P(t)|} \sum_{k \in \mathcal{W}_P(t)} c_k$$
   *Justification*: Percentage of eye closure over a rolling temporal horizon is the gold-standard NHTSA physiological fatigue metric, distinguishing isolated normal blinks from sustained drowsiness.

4. **Blink Rate ($f_5 = r_{\text{blink}}(t)$)** (blinks/min):
   A blink event is registered at $t$ when a contiguous closed-eye run ($c_k = 1$) of at least $N_{\text{min}} = 3$ frames terminates. Letting $\mathcal{B}(t)$ be the set of blink completion timestamps in $(t - 60\text{ s}, t]$:
   $$r_{\text{blink}}(t) = |\mathcal{B}(t)|$$
   *Justification*: Drowsy drivers exhibit altered blink cadence (either suppressed blinking during staring episodes or bursts of heavy blinks).

5. **Last Blink Duration ($f_6 = d_{\text{blink}}(t)$)** (seconds):
   $$d_{\text{blink}}(t) = t_{\text{end}}^{(b)} - t_{\text{start}}^{(b)}$$
   for the most recent completed blink $b$.
   *Justification*: Alert blinks last $0.10\text{--}0.25\text{ s}$, whereas sluggish drowsy blinks exceed $0.35\text{--}0.80\text{ s}$.

6. **EAR Temporal Velocity ($f_7 = \dot{\overline{\text{EAR}}}(t)$)** ($\text{s}^{-1}$):
   $$\dot{\overline{\text{EAR}}}(t) = \frac{\overline{\text{EAR}}(t) - \overline{\text{EAR}}(t_{\text{prev}})}{\Delta t}$$
   *Justification*: Captures eyelid closing/reopening speed; drowsy closures show slower downward velocity and delayed reopening.

---

## 2. Mouth & Yawn Dynamics (3 Features)

Using inner-lip landmarks $\mathbf{p}_{13}$ (top), $\mathbf{p}_{14}$ (bottom), $\mathbf{p}_{78}$ (left corner), $\mathbf{p}_{308}$ (right corner):

7. **Mouth Aspect Ratio ($f_8 = \text{MAR}(t)$)**:
   $$\text{MAR}(t) = \frac{\|\mathbf{p}_{13} - \mathbf{p}_{14}\|_2}{\|\mathbf{p}_{78} - \mathbf{p}_{308}\|_2}$$
   *Justification*: Measures vertical mouth opening relative to lip width, invariant to camera distance.

8. **Yawn Indicator ($f_9 = y_{\text{yawn}}(t)$)**:
   $$y_{\text{yawn}}(t) = \mathbb{I}[\text{MAR}(t) > \tau_{\text{MAR}}], \quad \tau_{\text{MAR}} = 0.60$$
   *Justification*: Explicitly separates large yawn apertures from speech or minor lip movements.

9. **MAR Temporal Velocity ($f_{10} = \dot{\text{MAR}}(t)$)** ($\text{s}^{-1}$):
   $$\dot{\text{MAR}}(t) = \frac{\text{MAR}(t) - \text{MAR}(t_{\text{prev}})}{\Delta t}$$
   *Justification*: Distinguishes slow yawn onset/recovery from rapid speech articulation.

---

## 3. 3D Head Pose & Angular Velocities (6 Features)

Six rigid facial anchor points (nose tip `1`, chin `152`, left eye outer corner `226`, right eye outer corner `446`, mouth corners `61, 291`) are matched against a canonical 3D anthropometric face model $\{\mathbf{X}_j\}_{j=1}^6$ via Perspective-$n$-Point (`cv2.solvePnP` with iterative Levenberg-Marquardt refinement and approximate intrinsics $f_x = f_y = W$, $(c_x, c_y) = (W/2, H/2)$):
$$[\mathbf{R}(t) \mid \mathbf{t}(t)] = \arg\min_{\mathbf{R}, \mathbf{t}} \sum_{j=1}^6 \left\| \mathbf{p}_j(t) - \Pi(\mathbf{K}[\mathbf{R}\mathbf{X}_j + \mathbf{t}]) \right\|_2^2$$
Decomposing $\mathbf{R}(t)$ yields Euler angles (wrapped symmetrically around $0^\circ$):

10–12. **Head Pitch ($f_{11} = \theta_{\text{pitch}}(t)$), Yaw ($f_{12} = \theta_{\text{yaw}}(t)$), Roll ($f_{13} = \theta_{\text{roll}}(t)$)** (degrees).
13–15. **Angular Velocities ($f_{14}, f_{15}, f_{16}$)** ($\text{deg/s}$):
$$\dot{\theta}_a(t) = \frac{\theta_a(t) - \theta_a(t_{\text{prev}})}{\Delta t}, \quad a \in \{\text{pitch}, \text{yaw}, \text{roll}\}$$
*Justification*: Captures forward head nodding ($\theta_{\text{pitch}} < 0$, sudden $\dot{\theta}_{\text{pitch}}$ snaps) and lateral head tilt/drop ($\theta_{\text{roll}}$) characteristic of impending microsleep.

---

## 4. Facial Landmark Motion & Summary Temporal Statistics (5 Features)

To measure non-rigid facial dynamics independently of translation and camera distance, all 468 landmarks are centered at the nose tip $\mathbf{p}_{\text{nose}}(t)$ and normalized by the inter-ocular distance $\text{IOD}(t) = \max(\|\mathbf{p}_{226}(t) - \mathbf{p}_{446}(t)\|_2, 1)$:
$$\hat{\mathbf{p}}_i(t) = \frac{\mathbf{p}_i(t) - \mathbf{p}_{\text{nose}}(t)}{\text{IOD}(t)}, \quad \delta_i(t) = \frac{\|\hat{\mathbf{p}}_i(t) - \hat{\mathbf{p}}_i(t_{\text{prev}})\|_2}{\Delta t}$$

16. **Mean Landmark Displacement Velocity ($f_{17} = \mu_{\delta}(t)$)**:
    $$\mu_{\delta}(t) = \frac{1}{468} \sum_{i=1}^{468} \delta_i(t)$$
    *Justification*: Captures overall facial restlessness vs. hypotonic stillness during drowsiness.

17. **Landmark Displacement Variance ($f_{18} = \sigma^2_{\delta}(t)$)**:
    $$\sigma^2_{\delta}(t) = \frac{1}{468} \sum_{i=1}^{468} \left(\delta_i(t) - \mu_{\delta}(t)\right)^2$$
    *Justification*: High variance indicates localized non-rigid action (e.g., yawning or blinking), whereas low variance with high $\mu_{\delta}$ indicates rigid head motion.

18. **Rolling EAR Mean ($f_{19} = \mu_{\text{EAR}, 15}(t)$)** & **19. Rolling EAR Std ($f_{20} = \sigma_{\text{EAR}, 15}(t)$)** over the trailing $N_{\text{roll}} = 15$ frames:
    $$\mu_{\text{EAR}, 15}(t) = \frac{1}{|R_t|} \sum_{k \in R_t} \overline{\text{EAR}}(t_k), \quad \sigma_{\text{EAR}, 15}(t) = \sqrt{\frac{1}{|R_t|} \sum_{k \in R_t} \left(\overline{\text{EAR}}(t_k) - \mu_{\text{EAR}, 15}(t)\right)^2}$$
    *Justification*: Smooths frame-level landmark noise and measures short-horizon eyelid instability.

20. **Continuous Eye-Closure Streak ($f_{21} = d_{\text{closed}}(t)$)** (seconds):
    $$d_{\text{closed}}(t) = \begin{cases} t - t_{\text{close\_onset}}, & \text{if } \overline{\text{EAR}}(t) < \tau_{\text{EAR}}, \\ 0, & \text{otherwise.} \end{cases}$$
    *Justification*: Directly exposes prolonged eyelid closure / microsleeps in real time without waiting for a blink to finish.

---

## 5. Failed Detection (No-Face) Policy

When MediaPipe Face Landmarker fails to detect a face (`landmarks is None`):
- If consecutive misses $m \le M_{\max}$ ($M_{\max} = 10$), spatial features $(\text{EAR}_L, \text{EAR}_R, \overline{\text{EAR}}, \text{MAR}, \theta_{\text{pitch}}, \theta_{\text{yaw}}, \theta_{\text{roll}})$ are carried forward from the last valid frame, all instantaneous velocities and landmark motion descriptors are zeroed ($\dot{\cdot} = 0$, $\mu_\delta = \sigma^2_\delta = 0$), and temporal counters advance by $\Delta t$.
- If $m > M_{\max}$ (or on frame 0), neutral baseline values are emitted ($\overline{\text{EAR}} = 0.30$, $\text{MAR} = 0.18$, pose $= 0^\circ$).
- Every frame logs `face_detected` $\in \{0, 1\}$, and detection failure rates are reported per split, subject, and eyewear condition.

---

## 6. Feature-Set Ablation Trade-Off (16 vs. 21 Features)

In our controlled feature-group ablation on the 900-frame NTHU-DDD training budget (`results/tables/feature_ablation.csv`):
- **16-feature subset (`Eye + Mouth + Head Pose`)** outperforms the 21-feature set on fixed-threshold accuracy (`0.5996` vs. `0.5230`), precision (`0.5894` vs. `0.5306`), specificity (`0.3512` vs. `0.0921`), and F1 (`0.6850` vs. `0.6680`), because adding rolling statistics and displacement variance increases dimensionality relative to the 421 training windows.
- **Full 21-feature set** achieves substantially higher **ROC-AUC** (`0.7204` vs. `0.6508`, `+0.0696`) and **recall** (`0.9013` vs. `0.8178`), showing stronger ranking separation of drowsy vs. alert windows at the cost of higher false-positive sensitivity when training subjects are scarce (2 drivers). We retain the 21-feature set for full ranking capacity while explicitly documenting this precision/specificity vs. AUC/recall trade-off.

