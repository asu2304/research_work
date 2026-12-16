# E36 shared brief: the expected gradient of ALL FIVE numbers at ANY point theta, from (P, alpha) only

Project folder F22 = /home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise
Read first: F22/README.md (sections 0-4), F22/src/five.py (the model, ~250 lines, THE definition),
F22/proofs/7_complete_theorem.tex (earlier asymptotic results: horizon H = 1+|a1|/p, c2* = b2/2 + 1/2 log((1-a)/a) + 0.514,
skip seed, etc. -- reuse its machinery where it helps). Earlier theta=0 work: F22/meetings/2026-12-16_wednesday_meet/
{b2,a2,c2}_pull.tex and F22/runs/e35_theory/*/REPORT.md; exact theta=0 code: experiments/e35_c2_formula.py.

## Goal
For theta = (p, a1, a2, b2, c2) (LOGIT units, as in five.py), alpha, and a transition table P, find an expression for
    G(theta; P, alpha, T) = E[ dL/dtheta ]   (5-vector; L = (2/T) sum_{i=T/2}^{T-1} -log q_i[x_{i+1}])
that is COMPUTABLE WITHOUT ANY SAMPLING from (P, alpha, theta) alone, and verify it against simulated gradients at many
different theta. Table-averaged G = mean over the 1296 tables. Main deliverables:
  (1) G_inf(theta) = lim_{T->inf} G   -- the "population gradient field" (p > 0 regime);
  (2) G_T(theta) at T = 100 (limit + finite-T corrections), matching simulation as closely as possible;
  (3) where the limit degenerates (p -> 0, e.g. the first Adam steps), a finite-T alternative.
Elegance matters: the final write-up shows the five expressions on one page in plain notation.

## Model (exact; src/five.py)
tokens x_0..x_T, signal S={0..3}, noise N={4..7}; nu_k = 1[x_k noise], sigma_i = 1[x_i signal].
Mask STRICTLY causal (key < query), except position 0 attends to itself.
layer 1: s1(t,k) = -p (t-k) + a1 nu_k ;  A1 = softmax_k ;  r_t = sum_{k<t} A1(t,k) e_{x_k}       (r_0 = e_{x_0})
layer 2: s2(i,j) = a2 nu_j + b2 sigma_i r_j[x_i] + c2 <r_i, r_j>_S ;  A2 = softmax_j ;  f_i = sum_{j<i} A2(i,j) e_{x_j}
readout: q_i = (f_i + b)/(1 + 1^T b),  b_sig = 0.01, b_noise = (1-alpha)(1+4 b_sig)/(4 alpha)  (alpha=1: 1e-9).
Note s2 = a2 nu_j + <u_i, r_j[S]> with the QUERY vector u_i = b2 sigma_i e_{x_i} + c2 r_i[S].
Data (experiments/e34_formula_vs_simulation.py::generate): table uniform over 1296 (TABLES there; 66 relabelling
orbits: experiments/e35_c2_exact_dp.py::shapes); first signal token uniform over S; then w.p. alpha emit a successor of
the state (prob 1/2 each), else uniform noise (state kept). Reducible tables: the chain ends in a closed class.
Gradient convention: dL/dtheta in LOGITS (same as runs/main/traj_x_*.npz 'grad'). Adam moves theta by -sign(G).

## Structure of the T -> inf limit (a lead, verify it)
For p > 0, r_t forgets the far past geometrically (and the noise veto a1 sets the horizon H = 1 + |a1|/p), so (x_j, r_j)
is a stationary process. Layer 2 has NO position term, so for a query deep in the sequence the normaliser
Z_i / i -> E_key[exp(a2 nu + <u_i, r>)] (law of large numbers over keys, keys far from the query are independent of it):
    f_i -> F(u_i) = E_key[ e^{a2 nu + <u_i,r>} e_x ] / E_key[ e^{a2 nu + <u_i,r>} ]
    L_inf(theta) = E_query[ -log( (F(u_i)[y] + b_y) / (1 + 1^T b) ) ],   y = x_{i+1}
and G_inf = grad L_inf (p and a1 act through r on BOTH the query side u_i and the key side r_j). Reducible tables:
average over closed classes with absorption probabilities. At p <= 0 (incl. theta = 0) r becomes the same for all keys:
the b2, c2, p, a1 parts of G_inf vanish and live at O(1/T) or O(lnT/T) (the theta=0 results). a2's part is O(1).
Exact facts to use as checks: b2 = c2 = 0 => dL/dp = dL/da1 = 0 exactly (gating). alpha = 1 => dL/da1 = dL/da2 = 0.
theta = 0 => G_a2(T->inf) = -P_a(inf) of the a2 work: P_a(inf) = alpha(1-alpha)[G_n - G_s] (see a2_pull.tex).

## Shared test points (the sim agent writes them; everybody uses the same file)
F22/runs/e36_field/sim/test_points.json :
  "traj": runs/main trajectory theta at alpha in {0.2,0.4,0.6,0.8,1.0} x Adam steps {0,1,2,5,10,20,50,100,300,1000}, T=100;
  "tsweep": theta = (alpha 0.6 and 0.8) x (steps 20, 100, 1000), T in {100, 200, 400, 800, 1600};
  "random": ~20 off-trajectory points (fixed seed) inside the box p in [0.3,6], a1 in [-25,0], a2 in [-6,0], b2 in [0,12],
            c2 in [-1,7], alpha in {0.4,0.6,0.8}, T=100.
Results: F22/runs/e36_field/sim/results.json (mean, s.e. per component, N, plus per-table means).

## Rules
- Write ONLY inside F22/experiments/e36_<yourtag>_*.py and F22/runs/e36_field/<yourtag>/ . Never delete files (deletion
  is blocked by a hook); never touch other folders or other agents' files (read them freely).
- Temp: export TMPDIR=~/.cache/ashu_tmp. Python: /home/hariguru/miniconda3/envs/ashu_env/bin/python.
- The box is heavily loaded (load ~300 on 64 cores; all 4 GPUs at 100% util, ~23 GB free each). CPU work: nice -n 10,
  torch/numpy threads <= 4. Only the sim agent may use a GPU (cuda:2 or cuda:3, keep < 6 GB). Keep single runs < ~30 min.
- Theory must be computable with NO sampling from (P, alpha, theta) (deterministic sums/enumerations/linear algebra with
  an explicit truncation error is fine; Monte Carlo is not). Simulation is only for verification.
- Be honest: label each result exact / proved / asymptotic / numerical. Report failures and where agreement breaks.
- Finish with a REPORT: write F22/runs/e36_field/<yourtag>/REPORT.md if you can (if writing .md is refused, put the full
  report text in your final message). Include: the formulas (LaTeX), code entry points, a table theory vs simulation
  (z-scores), and open issues.
