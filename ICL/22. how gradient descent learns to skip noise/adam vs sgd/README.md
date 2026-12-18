# Adam vs plain GD — full model vs five-number model (2026-12-18)

Question (from the advisor meeting): does the optimiser change *how* the circuit forms, and does our theory explain the difference?

## Setup
- Same task and data as folder 22 (V=8, T=100, loss on $[50,100)$), zero init, full batch, 3000 steps, $\alpha\in\{0.4,0.6,0.8,1.0\}$.
- **Full model**: every entry of $W^{(1)}_{qk}$ (108×108) and $W^{(2)}_{qk}$ (216×216) trainable — 93,312 numbers. Strict causal mask, $W_{ov}=I$ frozen, readout bias (as `src/f18.py`, no entry mask).
- **Five-number model**: `src/five.py`, parameters $(p,a_1,a_2,b_2,c_2)$.
- **Adam**: lr 1.0 on raw entries (project convention). **GD**: no momentum; lr in logit units chosen by a 300-step probe at $\alpha=0.6$ (`runs_probe/`): five-number lr 100, full lr 30. The full-model choice was the largest monotone lr (lr 50 spikes, lr 100 oscillates).
- For the full model the five numbers are read off every step as gauge-invariant block contrasts (`five_from_full` in `train.py`). On a five-number embedding the read-off returns them exactly (self-check: exact, CE identical).

## Results (`summary.json`, `figures/`)

| $\alpha$ | five Adam | five GD | full Adam | full GD | full GD $p$ | full Adam $p$ |
|---|---|---|---|---|---|---|
| 0.4 | 1.8410 | 1.8409 | 1.8338 | **1.8771** | 0.85 | 4.30 |
| 0.6 | 1.6967 | 1.6967 | 1.6890 | **1.7204** | 1.40 | 5.21 |
| 0.8 | 1.3847 | 1.3847 | 1.3763 | **1.4014** | 1.18 | 5.59 |
| 1.0 | 0.7471 | 0.7470 | 0.7361 | **0.9368** | 0.02 | 1.48* |

Values are the train CE at step 3000 and $p$ in logits. \*At $\alpha=1$, full-model Adam builds a previous-token head: distance 1 is preferred by 11 logits, which the fitted 1–5 slope understates. Full-model GD's layer-1 profile at $\alpha=1$ is flat to within 0.14 logits, so GD has no layer 1 at all.

1. **Five-number model: the optimiser does not matter.** Final loss is identical to $10^{-4}$, and $p,a_1,b_2,c_2$ agree. Only $a_2$ differs, and it is a flat direction. GD is even faster here.
2. **Full model: the optimiser matters a lot.** Under GD, layer 1 forms ~5–7× later (the onset of $p$ at half its final value is ~1600–2000 steps vs ~300 under Adam). The final loss is 0.025–0.20 nats worse. At $\alpha=1$, layer 1 never forms.
3. **Step 1.** Adam moves every block contrast by the same amount (sign step: $b_2$, $c_2$ each $+0.19$). In the full model, GD moves $a_2$ 8–50× more than $b_2$, and $c_2$ barely moves. This is consistent with our $b_2$ pull being small ($P_b\sim \ln T/T$); the ratio has not been checked against the formula quantitatively.

## Why: what the theory already says
- **Gating:** $\partial L/\partial W^{(1)}=0$ at zero, and the layer-1 gradient is proportional to the layer-2 weights $(b_2,c_2)$. So layer 1 waits for $b_2,c_2$.
- **GD's step is proportional to the gradient.** The $b_2$ pull is small ($\propto \ln T/T$), so under GD $b_2,c_2$ grow slowly, and layer 1 waits longer.
- **Tying = preconditioning.** In the five-number model, $\partial L/\partial p$ is the **sum** over its ~5,000 tied position entries, so GD on the tied model equals GD on the full model with each entry's lr multiplied by its group size. This is why GD is fine on the five-number model and slow on the full model.
- **Adam is (nearly) invariant to this.** A sign step moves each entry by lr regardless of how the gradient is split, so the full and tied models follow the same path.

Candidate statement for the paper: *the reduction to five numbers is exact for Adam's dynamics, but not for GD's. GD's gap is the group-size preconditioner, and our gating + $b_2$ pull results predict where GD stalls.*

## Caveats
- One seed per run. The GD lr was tuned at $\alpha=0.6$ only. At $\alpha=1.0$, full-model GD with lr 30 spikes (steps 8–30), so a smaller lr there is worth a check.
- The $p$ read-off is a near-field slope. For a "distance-1 spike" profile, read the profile itself (done above for $\alpha=1$).

## Files
`train.py` (training + read-off + self-check), `plot.py`, `runs/<model>_<opt>_lr<lr>/traj_x_<alpha>.npz` (five numbers every step, train loss, test loss on a log grid, gradient norms, full weights at 60 steps), `runs_probe/` (lr probe), `logs/`, `figures/fig_progression_x_<alpha>.png`, `figures/fig_step1.png`.

## Follow-up: does the five-number model capture GD's failure? (`measure_metric.py`, `metric.json`)
Full-model GD seen through the five numbers is $\Delta\theta_k=-\frac{\eta}{N_k}\,\partial L/\partial\theta_k$. The effective group size $N_k=g_k/R_k(\nabla_w L)$ was measured along the full-GD runs:

| $\alpha$ | $N_p$ | $N_{a_1}$ | $N_{a_2}$ | $N_{b_2}$ | $N_{c_2}$ |
|---|---|---|---|---|---|
| 0.4 | 18,288 | 14.8 | 5.8 | 3.0 | 2.9 |
| 0.6 | 16,554 | 14.7 | 5.8 | 2.3 | 2.9 |
| 0.8 | 7,390 | 12.6 | 5.6 | 3.0 | 3.0 |
| 1.0 | 29,466 | – | – | 3.0 | 3.0 |

The values are roughly stable along training (same order throughout); $N_p$ is the noisiest. $N_{b_2}=N_{c_2}=3$ exactly at $\alpha=1$, i.e. $|G|-1$ for a 4-entry diagonal whose gauge direction carries no gradient.

**Five-number GD with lr $\eta/N_k$** (`runs/five_sgd_lr30_precond/`, dotted black in the figures) **reproduces full-model GD** for $\alpha\le0.8$. It matches the loss, the late layer 1 and the late $c_2$. Train CE at step 3000 vs full GD: 1.8737 vs 1.8771, 1.7391 vs 1.7204, 1.4151 vs 1.4014. The onset of $p$ (half of its final value) is at 1229 / 1003 / 722 steps vs 1993 / 1629 / 1575 for full GD and ~100–300 for Adam. The step-1 update matches full GD; at $\alpha=1$ it is identical (0.105, 0.0134).

At $\alpha=1$ it does not match: 0.817 vs 0.937, and the full model never forms layer 1. Full GD at lr 30 is unstable there (loss spikes at steps 8–30), which the five-number model does not have.

=> The five-number model **does** capture GD's failure, once GD is written with the full model's per-number rates. Plain uniform-lr GD on five numbers is not the right reduction of full GD. Adam needs no correction, because sign steps ignore $N_k$.
