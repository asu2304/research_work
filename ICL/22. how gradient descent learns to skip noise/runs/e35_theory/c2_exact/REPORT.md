# c2_exact — exact (no-simulation) c2 pull P_c(T) from (P, α)
(Report of the c2 exact-computation agent, saved by the main session.)

**Headline:** the table-averaged pull is positive at T=100 for every α in [0.05, 1.00] (step 0.05), computed exactly. Per table it is not: ~20–48% of tables are negative; the whole positive average comes from tables with a transient signal state.

## 0. Files
`experiments/e35_c2_exact_dp.py` (exact DP: `run`, validation `val`/`valavg`, α-grid certificate `grid`), `e35_c2_exact_moments.py` (large-T moment DP + decomposition), `e35_c2_exact_analyze.py` (`exact`, `decomp`, `asym`, `pertable`).
Data here: `exact_summary.{txt,json}`, `grid_T100.{log,json}`, `per_shape_T100.json`, `decomp_summary.{txt,json}`, `asym_summary.{txt,json}`, `per_table_asym.json`, `val_per_table_T100.log`, `val_avg_T100.log`, `dp_a*_T{400,1000}.npz`, `mom_T400_e1.npz`, `mom_T20000_e20.npz`.

## 1. Method
h_j = c_j/j (h_0 = e_{x_0}); k = c_i[y]; vote_i = w(k)/i²·(A1 − (k/i)A2). Running statistics c[s], B[s] = Σ_j h_j[s], M[s] = Σ_j 1[x_j=y]h_j[s], Q2 = Σ_s c[s]², A1 = Σ_s c[s]M[s], A2 = Σ_s c[s]B[s]. On emitting token a at t ≥ 1:
- a ∈ S: A1 += 1[a=y](Q2+c[a])/t + M[a]; A2 += (Q2+c[a])/t + B[a]; Q2 += 2c[a]+1; M[s] += 1[a=y]c[s]/t; B[s] += c[s]/t; c[a] += 1.
- a ∈ N: A1 += 1[a=y]Q2/t; A2 += Q2/t; M[s] += 1[a=y]c[s]/t; B[s] += c[s]/t.
Affine and closed ⇒ DP over m[stat, z, k] = E[stat·1[state z, count k]] is exact. E[vote_i] = Σ_{z,k} w(k)P2(z,y)(m[A1] − (k/i)m[A2])/i², P2 = α(1−α)P + α²P² (signal y), (1−α)/4 (noise y). One run gives every T; 66 orbits; O(80·T²) per (orbit, target).
Large-T variant: carry E[k^p·stat·1[z]] (p ≤ 4), expand w to order 3 around the class mean; P_c(1000) at α=0.6: 5.1797e-5 (moment) vs 5.1771e-5 (exact). No rigorous remainder bound.

## 2. Validation (all within 2 s.e.)
Per table (T = 20, 50, 100; 13 checks): z ∈ [−0.96, +1.58]. Averages at T=100: α = 0.1/0.2/0.4/0.6/0.8/1.0 → z = −0.42/−0.18/−0.76/−0.40/−0.84/−0.24. The brief's α=0.6, T=1e4 value (N=400) was a fluctuation (z=−4.7); re-simulation with N=2000 agrees with the DP.

## 3. Certificate and per-table signs at T=100
| α | avg | # tables <0 | irreducible contrib. | transient contrib. | min over transient |
|---|---|---|---|---|---|
| .05 | 2.31e-7 | 234 | +1.8e-7 | +5e-8 | −2e-7 |
| .10 | 1.67e-6 | 144 | +8.9e-7 | +7.8e-7 | −1.1e-6 |
| .15 | 5.18e-6 | 192 | +1.5e-6 | +3.6e-6 | −6e-7 |
| .2 | 1.19e-5 | 228 | +1.5e-6 | +1.03e-5 | +2.0e-6 |
| .4 | 9.59e-5 | 480 | −7.0e-6 | +1.03e-4 | +4.5e-5 |
| .6 | 3.18e-4 | 591 | −2.5e-5 | +3.43e-4 | +1.7e-4 |
| .8 | 7.16e-4 | 618 | −4.5e-5 | +7.61e-4 | +4.1e-4 |
| 1.0 | 1.32e-3 | 573 | −6.2e-5 | +1.38e-3 | +7.9e-4 |
Full 20-point grid: `grid_T100.json`. Most negative: orbit 40 [[0,1],[0,2],[1,3],[2,3]] (doubly stochastic), −2.37e-4 at α=0.6. Two-class tables exactly 0.

## 4. Exchangeability lemma (proved)
If keys are exchangeable given (counts N, target y): E[Σ_j n_y(j)h_j[s] | N] = N_yN_s/i = E[fΣ_j h_j[s] | N] ⇒ E[X | N,y] = 0 ⇒ E[vote | N,y] = 0. Uses h_0 = e_{x_0} (the self-key term cancels the Piece-B same-position term exactly for i.i.d. tokens). Corollaries: two-class tables give 0; c2 measures non-exchangeability: (a) start/burn-in (+), (b) Markov lag correlations, (c) target correlation (negligible).

## 5. Decomposition (exact; ×1e-5, T=100, all tables)
| α | total | A_hit | A_PB | L | Hf | Wf |
|---|---|---|---|---|---|---|
| .2 | 1.19 | 13.6 | −12.8 | −.08 | +.65 | −.22 |
| .4 | 9.59 | 48.2 | −37.2 | −.12 | +.62 | −1.97 |
| .6 | 31.8 | 91.6 | −54.2 | −.01 | −.95 | −4.69 |
| .8 | 71.6 | 136.7 | −53.2 | +.26 | −4.2 | −7.85 |
| 1.0 | 132.1 | 179.1 | −28.1 | +.72 | −9.3 | −10.2 |
α=0.6 by group: irreducible −2.47 (A_hit +17.0, A_PB −17.8, Hf +2.6, Wf −4.2); one-transient +10.9; two-transient +23.4.

## 6. Large T
T·P_c = 2ln2[c(α) + α²E[K](lnT − ln2/2)] + O(lnT/T), K = Σ_classes absorb·Σ_y g_y Σ_s π_s² D(s,y), g_y = απ_y/(απ_y+b_sig) (lnT term = b_sig remainder since D1 = 0).
| α | T=1e3 | 2e3 | 5e3 | 1e4 | 2e4 | fitted slope | α²E[K] | c |
|---|---|---|---|---|---|---|---|---|
| .2 | .00314 | .00353 | .00384 | .00398 | .00407 | 3.45e-5 | 3.55e-5 | .00267 |
| .4 | .01872 | .01985 | .02070 | .02108 | .02133 | 8.83e-5 | 8.98e-5 | .01468 |
| .6 | .05180 | .05386 | .05540 | .05605 | .05648 | 1.45e-4 | 1.47e-4 | .03960 |
| .8 | .10519 | .10836 | .11068 | .11165 | .11228 | 2.03e-4 | 2.05e-4 | .07942 |
| 1.0 | .18071 | .18509 | .18825 | .18957 | .19041 | 2.62e-4 | 2.64e-4 | .13535 |
Per-table slope vs α²K: corr 0.9999. (Main session note: c(α) agrees with the c2_expand closed form E β = 0.00263 / 0.0395 / 0.13517 at α = 0.2 / 0.6 / 1.)

## 7. Status
Exact: DP identity; T=100 certificate (float64, not interval arithmetic); all T ≤ 400 (T ≤ 1000 at α=0.6). Proved: exchangeability lemma. Numerical: lnT coefficient; c(α) (closed form supplied by c2_expand). Beyond T=1000: delta method without rigorous bound. Open: why doubly-stochastic tables have c=0 (c2_expand: mean-field term vanishes identically), remainder bounds, h_0 convention dependence.
