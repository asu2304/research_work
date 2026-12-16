# Shared brief: expected first-step gradients of a2 and c2 at theta = 0

Project folder: /home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise   (call it F22)
Full background (data, model, b2 proof that we want to mirror): F22/meetings/2026-12-11_friday_meet/README_b2_pull.md
Read sections 2-12 there first. The b2 report: F22/meetings/2026-12-16_wednesday_meet/b2_pull.tex.

## Setup (exact)
V=8, signal S={0,1,2,3}, noise N={4..7}. Each sequence: table P uniform over 1296 tables (each signal state has 2
distinct successors, prob 1/2 each). Generation (experiments/e34_formula_vs_simulation.py::generate): before the first
signal token there is no state; at each step w.p. alpha emit successor of state (the first signal token is uniform over
S) and update state; w.p. 1-alpha emit uniform noise, state unchanged. Tokens x_0..x_T, queries i in [T/2, T),
target y = x_{i+1}. Loss L = (2/T) sum_i -log q_i[y].
q_i = (f_i + b)/(1 + 1^T b), b_sig = 0.01, b_noise = (1-alpha)(1+4 b_sig)/(4 alpha)  (alpha=1: b_noise=1e-9).
At theta=0: layer-1 output h_j = histogram of x_0..x_{j-1} (h_0 = e_{x_0}); layer 2 uniform over keys j<i, so
f_i[y] = share of y among x_0..x_{i-1}. Scores: s2_ij = a2 nu_j + b2 sigma_i h_j[x_i] + c2 <h_i, h_j>_S.

## Exact per-query votes (covariance law), VERIFIED against autograd to all digits (experiments/e35_a2_c2_pull.py)
w_i = 1/(f_i[y] + b[y]);  X_i(s,y) = (1/i) sum_{j<i} 1[x_j=y] h_j[s] - f_i[y] (1/i) sum_{j<i} h_j[s]
  a2 : vote = w_i f_i[y] (nu(y) - n_i)          n_i = noise share among keys x_0..x_{i-1}
  b2 : vote = sigma_i w_i X_i(x_i, y)           (already done; leading term 2ln2 (lnT/T) alpha^3 E[S])
  c2 : vote = w_i sum_{s in S} h_i[s] X_i(s, y)  (EVERY query, signal or noise; h_i = histogram of x_<i)
P_kappa = E[(2/T) sum_i vote_i].  "a2 < 0" means P_a = -dL/da2 < 0 (a2 goes DOWN at step 1);
"c2 > 0" means P_c = -dL/dc2 > 0 (c2 goes UP). Measured step 1: a2 -0.096, b2 +0.096, c2 +0.096 (Adam sign step).

## Measured (simulation, mean (s.e.)), columns P_a, P_b, P_c
alpha T      P_a                 P_b                  P_c
0.2  100   -1.0613e-01(2.7e-04) +1.8624e-04(6.5e-06) +8.8384e-06(2.1e-06)
0.2  1000  -1.1161e-01(2.0e-04) +3.7414e-05(9.4e-07) +2.5135e-06(5.0e-07)
0.2  10000 -1.1224e-01(2.9e-04) +5.5588e-06(2.9e-07) +2.6821e-07(1.8e-07)
0.6  100   -1.4197e-01(2.9e-04) +3.0353e-03(2.4e-05) +3.2229e-04(1.1e-05)
0.6  1000  -1.3985e-01(2.1e-04) +5.0939e-04(6.4e-06) +5.0002e-05(3.6e-06)
0.6  10000 -1.3983e-01(2.3e-04) +6.7043e-05(2.5e-06) +1.9987e-06(7.6e-07)
1.0  100    0 exactly            +1.0361e-02(5.3e-05) +1.3088e-03(2.9e-05)
1.0  1000   0                    +1.6289e-03(1.9e-05) +1.8933e-04(1.1e-05)
1.0  10000  0                    +2.1572e-04(7.6e-06) +1.5945e-05(4.6e-06)
P_c looks like O(1/T) (maybe with a small lnT/T piece) -- or possibly something else; establish it. P_a is O(1).

## Leads already found (verify, don't trust)
a2: the noise coin is independent of the past, so with g(f)=f/(f+b):
  P_a(T->inf) = alpha(1-alpha) [ alpha/(alpha+1+4b_sig) - sum_y pi_y * alpha pi_y/(alpha pi_y + b_sig) ]
  (noise target: f -> (1-alpha)/4 gives g = alpha/(alpha+1+4b_sig) exactly by the choice of b_noise; signal target y has
  marginal pi_y (stationary law of the signal chain, absorption-weighted for reducible tables), f -> alpha pi_y.)
  x -> x * g(alpha x) is convex, so sum_y pi_y g(alpha pi_y) >= g(alpha/4) = alpha/(alpha+4 b_sig) > alpha/(alpha+1+4b_sig):
  P_a(inf) <= -alpha^2(1-alpha)/((alpha+1+4b_sig)(alpha+4b_sig)) < 0 for every table and every b_sig >= 0.
  Finite T: the noise count among i keys is (close to) Binomial(i, 1-alpha) (check the first-token handling),
  noise-identity counts are multinomial given that; the signal part = DP over (signal-chain state, count of y).
  => P_a at any finite T should be computable EXACTLY from (P, alpha) with an O(T^2) DP, no simulation.
c2: vote = sum_s h_i[s] * (b2-type covariance X_i(s,y)) * w. The query weight h_i[s] -> alpha pi_s is ~deterministic,
  and sum_s pi_s D(s,y) = 0 (pi^T Z = pi^T) and D 1 = 0, so the lnT/T term that drove b2 nearly cancels (only a b_sig
  remainder may survive). The surviving O(1/T) terms plausibly come from: fluctuation of h_i correlated with X_i and
  with y (h_i contains x_{i-1}, two steps before y), Piece-B (f * mean h) cross-covariances (a noise key displaces
  signal mass from LATER histograms), weight-w fluctuation, burn-in. We need the exact coefficient c(P, alpha) with
  P_c = c/T + o(1/T) (plus any lnT/T piece), and a proof that the total is > 0.

## Rules
- Write ONLY inside F22/experiments/e35_<yourtag>_*.py and F22/runs/e35_theory/<yourtag>/ . Never delete files
  (deletion commands are blocked by a hook); never touch other folders. Temp dir: export TMPDIR=~/.cache/ashu_tmp.
- CPU only (GPUs are saturated by other users); keep each verification run under ~20 min, torch.set_num_threads(8).
  Other agents run in parallel on the same box: be modest.
- Reuse experiments/e35_a2_c2_pull.py (pulls_per_sequence, check_autograd) and experiments/e34_formula_vs_simulation.py
  (generate, bias, TABLES, S_table, recurrent_classes) by import. Run scripts from F22/experiments.
- The final answer must be: an expression computable from (P, alpha) alone (matrix formulas: pi, Z=(I-P+Pi)^-1,
  D=Z-I, etc.), a proof of the sign (by hand if at all possible; a finite exact check over the 66 table shapes /
  1296 tables is an acceptable fallback), an explicit statement of which steps are exact and which are asymptotic
  with what error order, and a numeric check of theory vs simulation (and vs an exact DP where possible) at several
  alpha and T.
- Elegance matters: the user wants an A*-level, easy-to-read result. Prefer a decomposition into a few named,
  interpretable mechanisms.
- Report in F22/runs/e35_theory/<yourtag>/REPORT.md : the result, the full derivation, the checks (numbers), and
  what remains open. Be honest about anything unproved. Your final message should summarise the result in <40 lines.
