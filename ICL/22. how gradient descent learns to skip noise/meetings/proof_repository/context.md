# CONTEXT — read this first

This folder is the complete proof repository for an ICML submission. Read this file alone to learn what the project
is, why it matters, what the paper claims, and where each proof lives. Then open
`00_paper_theory__start_here/paper_theory.pdf`.

Working title: **How Gradient Descent Builds a Noise-Skipping Induction Head**. The new angle, decided 2026-12-18:
*why plain gradient descent builds it late while Adam does not.*

Maths is written in LaTeX ($\dots$ inline, $$\dots$$ display). Status tags used throughout: **exact** = holds for
every parameter value, data set and step; **limit** = proved as $T\to\infty$; **leading order** = proved as
$\theta\to0$; **measured** = numerical fact, not proved.

---

## 1. The research question

Transformers learn *in context*: they read a sequence, infer its hidden rule, and predict the next token. The textbook
circuit for this is the **induction head**: "find earlier places where the current token occurred and copy what came
next". Prior work studies it on clean data.

We add **distractor (noise) tokens** at a swept density. The causal parent of the next token can then sit at an
**unbounded distance** behind a run of noise. The model must first *recover the hidden state* by skipping the noise,
and only then do induction. We ask:

1. **What circuit** does a 2-layer attention model need? A noise-skipping layer 1 feeding an induction layer 2.
2. **How does gradient descent build it from zero initialisation**, in what order, and why?
3. **(New, main hook.)** **Why does plain gradient descent build it far more slowly than Adam?**

## 2. The task (data)

- Vocabulary $V=8$: **signal** tokens $S=\{0,1,2,3\}$, **noise** tokens $\{4,5,6,7\}$.
- **Each sequence draws its own transition table** $P$: every signal state has exactly 2 successors, each with
  probability $\tfrac12$. So there are $6^4=1296$ possible tables. The table is never shared across sequences, so it
  must be inferred in context.
- Generation with **threshold $\alpha$**:
  - with probability $\alpha$, emit a successor of the current state (the state updates);
  - with probability $1-\alpha$, emit a uniform noise token (the state is kept).
  - Small $\alpha$ means dense noise.
- Length $T=100$; the loss is the cross-entropy on positions $[50,100)$, with target $y_i=x_{i+1}$.
- Data: 25,000 training and 10,000 test sequences per $\alpha$. $\alpha\in\{0.2,\dots,1.0\}$ has been studied; the
  main values are $0.4, 0.6, 0.8, 1.0$.
- The best achievable loss, knowing the true table, is "ideal-$\alpha$". Any context-only predictor sits a finite-sample
  gap (~0.05 nats) above it.

## 3. The model, and its reduction to five numbers

**Full model.** Two attention layers in combined form ($W_{qk}$, $W_{ov}$).
- Inputs: one-hot token ⊕ one-hot position, dimension 108.
- Layer 1: $W^{(1)}_{qk}\in\mathbb R^{108\times108}$.
- Layer 2 sees $[e_{x_i};\mathrm{pos}_i;r_i]$ with $r$ = layer 1's output: $W^{(2)}_{qk}\in\mathbb R^{216\times216}$.
  In total that is **93,312 numbers**.
- $W_{ov}=I$, frozen. Layer 2's output $f_i$ is therefore already a probability distribution.
- Readout $q_i=(f_i+b)/(1+\mathbf 1^\top b)$ with a fixed bias:
  - $b_{\rm sig}=0.01$;
  - $b_{\rm noise}=(1-\alpha)(1+4b_{\rm sig})/(4\alpha)$.
- Strictly causal mask (a token never attends to itself; position 0 sees itself).

**Reduction**: 93,312 → 10,060 (keep the entries that are used, verified by ablation) → **5** (tie by symmetry):

$$s^{(1)}_{jk}=-p\,(j-k)+a_1\nu_k,\qquad s^{(2)}_{ij}=a_2\nu_j+b_2\,\sigma_i\,r_j[x_i]+c_2\langle r_i,r_j\rangle_S .$$

Here $\nu_k=1$ if token $k$ is noise, $\sigma_i=1-\nu_i$, and $r_j$ = layer 1's output at $j$.

| number | job |
|---|---|
| $p$ | layer 1 prefers recent tokens (recency) |
| $a_1$ | layer 1 vetoes noise tokens ($p$ + $a_1$ = **skip the noise, recover the state**) |
| $b_2$ | **induction**: attend to keys whose recovered state equals the current token |
| $c_2$ | **use the recovered state** when the current token is noise |
| $a_2$ | layer 2 stops copying noise tokens |

Each number is a fixed **pattern** $E_k$ written into the full matrices: $W=\sum_k\theta_kE_k$. For example,
$E_{b_2}=I$ on the $4\times4$ signal block (token row × $r$ column). The ideal ("hand") circuit: layer 1 outputs the
one-hot of the last signal token (the Markov state), and layer 2 copies what followed earlier visits to that state.

**Why the five numbers are legitimate.**
- Relabelling symmetry ties the entries (exact; folder `07`).
- GD on the five numbers reaches the same loss as the 10,060-entry model.
- The five-number theory transfers to the large models (see §6).

## 4. The training story (Adam, zero initialisation)

1. At $\theta=0$ attention is uniform; layer 1 outputs the token histogram $h_j$ of the past.
2. **Layer 2 moves first**: layer 1's gradient is exactly zero (gating).
3. The **induction weight $b_2$ switches on** for every table.
4. **Induction teaches layer 1 to skip**: its first move is towards recency and towards vetoing noise. The veto push is
   $(1-\alpha)\times$ the induction pull.
5. The veto keeps growing; $c_2$ settles at a **compromise $c_2^\star$**, not at the hand construction; $b_2$ settles or
   keeps drifting depending on the noise density.

In one line: **the later layer is learned first and then teaches the earlier one.**

## 5. The theory: one tool, four results (folders 00–07)

- **TOOL — covariance law (exact).** For a number $\lambda$ that enters layer 2's scores, with
  $w_i=1/(f_i[y_i]+b[y_i])$:
  $$-\partial\ell_i/\partial\lambda=w_i\,\mathrm{Cov}_{j\sim A_i}\big(\mathbf 1[x_j=y_i],\,\partial s_{ij}/\partial\lambda\big).$$
  A number is pushed up when the keys it favours hold the answer.
- **R1 — gating (exact).** For every $\theta$: $\nabla_{(p,a_1)}L=b_2U(\theta)+c_2W(\theta)$. Layer 1 receives no
  gradient while $b_2=c_2=0$. Folder `07`.
- **R2 — the induction pull (limit + exact sign).**
  $$\lim_{T\to\infty}\tfrac{T}{\log T}\big(-\partial_{b_2}L\big)\big|_0=2\ln2\,\alpha^3\,\mathbb E[S(\alpha)],$$
  where
  - $S=\sum_y C_y/(\alpha\pi_y+b_{\rm sig})$ and $C_y=\sum_v\pi_v^2P(v,y)D(v,y)$;
  - $D=(I-P+\Pi)^{-1}-I$.

  $C_y\ge0$ for all 1296 tables (exact rational enumeration, plus a proof by cases), so $b_2$ is pushed **up**. The
  pull is small, of order $\log T/T$. Folder `01`; its four lemmas are:
  - the covariance law;
  - the **lag lemma** (noise cancels from the lag sum);
  - mixing gives an $O(1/T)$ error;
  - the sign of $C_y$.

  Simulation with very long contexts confirms the formula. The error is $c/T$: $T\cdot$(sim − sharp) is flat from
  $T=10^2$ to $10^5$.
- **R3 — skip seed (limit).** Near 0, layer 1 descends along $-(b_2U_0+c_2W_0)$, with:
  - $-U_0^{(p)}\to\tfrac{\alpha^3}{2}\mathbb E[S]\ge0$ (recency);
  - the $a_1$ component equal to $-(1-\alpha)\times$ the $b_2$ pull (veto in proportion to the noise).

  Folder `02` (also `03`: Adam's exact steps 1 and 2).
- **R4 — the $c_2$ balance (late-regime limit).**
  $$c_2^\star-b_2/2\to\tfrac12\log\tfrac{1-\alpha}{\alpha}+\kappa,\qquad\kappa=0.514\ \text{(from the table distribution alone)}.$$
  This matches GD within 0.07 for $\alpha\in[0.6,0.99]$. Folder `04`.

**Supporting and appendix material:**
- `05` — the veto keeps growing while $c_2\le c_2^\star$.
- `06` — when $b_2$ settles (finite optimum iff $K_{\rm cost}>K_{\rm gain}$).
- `08` — the middle stage under Adam is a straight line of sign steps.
- `09`, `10` — exact first-step pulls on $a_2$ and $c_2$ at every $T$.
- `11` — the expected gradient at any $\theta$.

## 6. The new hook: plain gradient descent vs Adam (folder `12_gd_vs_adam`)

**Observation** (zero init, full batch, 3000 steps; GD learning rate chosen by a probe at $\alpha=0.6$):
- **Five-number model:** GD and Adam end at the same loss (to $10^{-4}$); GD is even faster.
- **Full 93,312-entry model:** GD forms layer 1 **5–7× later**. $p$ reaches half its final value at step ~1600–2000,
  vs ~300 under Adam. GD also ends 0.025–0.2 nats worse.

| train CE after 3000 steps | $\alpha=0.4$ | $0.6$ | $0.8$ | $1.0$ |
|---|---|---|---|---|
| full, Adam | 1.8338 | 1.6890 | 1.3763 | 0.7361 |
| full, GD | 1.8771 | 1.7204 | 1.4014 | 0.9368 |
| five, Adam / GD | 1.8410 / 1.8409 | 1.6967 / 1.6967 | 1.3847 / 1.3847 | 0.7471 / 0.7470 |

**Why the five-number model still explains it** (`rates_lemma.pdf`):
- Tying gives a number the **sum** of its entries' gradients (chain rule), so GD on a tied number takes a step $N$ times
  larger than the full model, which moves each entry by its own gradient.
- Seen through the five numbers, full GD is GD with a separate rate per number:
  $$\dot\theta_k=-\tfrac{1}{N_k}\,\partial_kL .$$
- The rates:
  - $N_{b_2}=N_{c_2}=3$. Exact at $\alpha=1$: 4 tied entries minus the one direction (a row shift) that cannot change
    the model. The proof is a gauge lemma: each query row of the gradient sums to zero over every complete key group.
    Measured 2.98–3.15 for $\alpha<1$.
  - $N_{a_2}\approx5$–$8$ and $N_{a_1}\approx11$–$15$: an exact formula plus an approximate closed form.
  - $N_p=\Omega(T^2)$: proved given R3. Measured $\approx3.6\,T^2\approx3.6\cdot10^4$ at $T=100$.
- With these rates, **five-number GD reproduces the full model's slow GD**: CE 1.8737 / 1.7391 / 1.4151 vs full GD
  1.8771 / 1.7204 / 1.4014. With one rate for all, it is as fast as Adam.

**Delay theory** (`delay_proposition.pdf`; combined statement in `gd_vs_adam_theorem.pdf`):
- **GD (leading order).** $b_2$ grows linearly at rate $P_b/N_{b_2}$, so by gating $p$ grows quadratically:
  $$p_t\approx\tfrac{K}{2N_p}\eta^2t(t-1),\qquad t_{\rm GD}(\varepsilon)\approx\frac1\eta\sqrt{\frac{2\varepsilon N_{b_2}N_p}{\kappa_bP_b}} .$$
  There is also an exact sandwich bound, and an exact speed limit $t_{\rm GD}\ge\varepsilon N_p/(\eta\bar g_p)$ valid at
  all times.
- **Sign descent (exact; Adam's early-step idealisation).** $b_2=c_2=\eta_st$ and $p_t=\eta_s(t-1)$, so
  $t_{\rm SD}=1+\lceil\varepsilon/\eta_s\rceil$. No $P_b$ and no $N_k$ appear. Sign descent is invariant to any
  diagonal preconditioner.
- **Prediction.** $t_{\rm GD}/t_{\rm SD}\propto\sqrt{N_{b_2}N_p/(\kappa_bP_b)}$, i.e. $\propto T^{3/2}/\sqrt{\log T}$.
- **Checks.**
  - Predicted layer-1 onset times match within 1–3% at $\alpha=0.6, 0.8$ (e.g. 320 measured vs 318 predicted).
  - The $\sqrt{N_p}$ law holds over $N_p=10^2$–$10^5$ (log–log slope 0.48–0.55).
  - At $\alpha=0.4$ the prediction is 15–33% late.

**One-line takeaway:** layer 1 can start only once layer 2 pulls it (gating); that pull is weak ($\log T/T$); and
full-model GD gives layer 1's recency a rate $\sim1/T^2$. GD multiplies these small numbers, and Adam's sign step
discards them.

## 7. Why this is publishable, and what is new

Relevant prior work:
- **Edelman et al. 2024** (2402.11004): per-sequence transition tables, multi-phase dynamics. Our zero-init start *is*
  their unigram phase.
- **Nichani–Damian–Lee 2024** (2402.14735) and **"Unveiling Induction Heads"** (2409.10559): provable 2-layer
  induction dynamics on clean Markov chains.
- **Selective Induction Heads** (2509.08184): lag selection with fixed transitions.
- **Adam vs SGD on transformers**: block-heterogeneous curvature (Zhang et al. 2024); sign descent (Kunstner et al.
  2023); heavy-tailed class imbalance (Kunstner et al. 2024). These citations are to be verified.

**What is ours:**
1. Recovering the state past unbounded noise is a new primitive that a fixed-lag head cannot express.
2. A **derived** (not measured) mechanism for the GD–Adam gap: gating × weak induction pull × the group-size rate $N_p$.
3. Exact, table-level formulas (the $b_2$ pull for all 1296 tables, the $c_2^\star$ law).
4. A five-number reduction that is faithful to the 93,312-entry model once optimiser rates are accounted for.

## 8. Scope and honest limitations

- **R2 and R3 are $T\to\infty$ limits.** At $T=100$ the constants are off by 20–25%, and by up to 2× at
  $\alpha\le0.4$. Exact finite-$T$ values are in folders `01`, `09` and `10`.
- **$\alpha<1$ is assumed.** At $\alpha=1$ three period-2 tables break the lag sum. Full-model GD at $\eta=30$ is
  unstable at $\alpha=1$.
- **The delay theory covers early training only** ($b_2\lesssim2$–$3$ logits); after that only the speed limit applies.
  Adam ≈ sign descent holds only until the first sign change (steps ~10–20).
- **$N_p$ is not constant**: it falls 3–5× as layer 1 localises. A constant-$N$ five-number model matches full GD in
  scale, not curve for curve.
- **Measured, not proved:** $c(\alpha)$ in $N_p=c(\alpha)T^2$; $P_c,\kappa_c>0$; $P_b>0$ at finite $T$.
- **Not yet done before submission:**
  - multiple data seeds (training is deterministic given the data, so a "seed" means a new dataset; ~3 h of GPU time);
  - a $T$-sweep ($T=50,200$) to test the $T^{3/2}/\sqrt{\log T}$ prediction;
  - the related-work positioning.

## 9. Map of this folder

| folder | contents | role |
|---|---|---|
| `00_paper_theory__start_here` | the tool + R1–R4 on one page each | **start here** |
| `01_b2_pull__induction_switches_on` | R2 + covariance law, lag lemma, mixing, sign | main |
| `07_exact_statements__gating_order_symmetry` | R1, learning order, symmetry ties | main |
| `02_skip_seed__layer1_first_move` | R3 | main |
| `04_c2_balance__where_state_weight_settles` | R4 | main |
| `12_gd_vs_adam` | rates lemma, delay proposition, combined theorem, figure | **main (new hook)** |
| `03`, `05`, `06`, `08`, `09`, `10`, `11` | Adam steps 1–2, veto persistence, $b_2$ settling, middle stage, $a_2$/$c_2$ first steps, gradient field | appendix |
| `_old_versions`, `_agent_briefs`, `_preview`, `_rename_map.txt` | history only | ignore |

- Each lemma is one PDF with its `.tex` next to it. `checks/` holds the scripts and logs behind every quoted number.
- `12_gd_vs_adam/gd_vs_adam_theorem.tex` refers to `theory/rates/…` and `theory/delay/…`. Those are the two documents
  `rates_lemma.pdf` and `delay_proposition.pdf` in the same folder.
- **Code and runs are not in this folder.** They are in the project folder `22. how gradient descent learns to skip
  noise/`:
  - `src/five.py` (the five-number model), `src/f18.py` (the full model);
  - `experiments/`;
  - `adam vs sgd/` (training, read-off, $N_k$ measurement, runs, figures, README).

**Suggested reading order:** this file → `00` → `07` → `01` → `02` → `04` → `12` (theorem, then rates, then delay) →
appendix as needed.
