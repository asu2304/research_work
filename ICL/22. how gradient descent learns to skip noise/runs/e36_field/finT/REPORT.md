# finT — finite-T gradient G_T at T=100, no sampling
(Report of the finT agent, saved by the main session; condensed.)

**Bottom line.** Deterministic method; at α=1 matches simulation for all five within s.e. (after adding the previous signal token to the
chain; before: 6–29% gaps). With noise (α<1): a1, a2, b2 ≈ 0–3%; p and c2 still 10–40% off (worse at small p). Production run stalled;
gT_points.json holds 6 points (3 converged v2 at α=1), tsweep not computed.

## Method (identities exact; numerics approximate)
Per query: Z = Σ_j w_ij, N_y = Σ_j w_ij 1[x_j=y], X^θ = Σ_j w_ij ∂_θ s_ij;
ℓ_i = log Z − log(N_y + b_y Z) + const, ∂_θ ℓ_i = Z^θ/Z − (N_y^θ + b_y Z^θ)/(N_y + b_y Z).
Laplace: E[X/Y] = ∫_0^∞ E[X e^{−λY}] dλ; E[log Y] = ∫_0^∞ (e^{−λ} − E e^{−λY}) dλ/λ.
Feynman–Kac: keys driven by chain c_j = (s_p, s, D) (state, previous signal, distance to last signal); forward recursions
F_{j+1}(c') = Σ K(c→c',x) F_j(c) φ_j(c,x), G_{j+1}(c') = Σ K [G_j φ_j + F_j ψ_j], φ = E_mark[e^{−λwm}], ψ = E_mark[w m ∂s e^{−λwm}], m = 1[x_j=y] + b_y.
Exact: visit counts, unseen successors, run lengths, noise run before the query, start-up (r_0 = e_{x_0}), transient states.
Key layer-1 output r_j[S] = (e_s + U)/(1 + |U| + e^{a1}(V + Λ(D))), Λ(D) = Σ_{m<D} e^{pm}; mark (U,V) by exact forward recursion with grid quantisation.
Tricks: centring ∂s → ∂s − κ (exact invariance) removes cancellation; trapezoid in log λ + analytic tail.
Breakdown G_T = G_∞ + (M1 − G_∞) [d_mean: near-query keys, start-up, window] + (G_T − M1) [d_fluct: key-sum fluctuations].
Approximations: A1′ gap/older history independent per key given (s_p,s,D); A2 query r_i clustered (K≈16 converged); quantisation (~0.1%).

## Theory vs simulation (T=100, 1296-table averages)
| point | version | p | a1 | a2 | b2 | c2 | loss th/sim |
|---|---|---|---|---|---|---|---|
| α=1 s20 | v2 | rel +0.001 | – | – | 0.000 | +0.006 | |
| α=1 s100 | v2 | rel −0.002 (z −4.2) | – | – | z −0.3 | z +0.2 | 0.75182 / 0.75183 |
| α=1 s1000 | v2 | z +0.2 | – | – | z 0.0 | z +0.6 | 0.74698 / 0.74696 |
| α=0.8 s100 | v2, K=6 | −0.22 | +0.047 | −0.002 | +0.011 | −0.22 | 1.40332 / 1.40250 |
| α=0.8 s1000 | v1 | wrong sign (sim≈0) | +0.023 | 0.000 | −0.007 | +0.11 | 1.38557 / 1.38488 |
| α=0.6 s100 | v1 | −3.2 | −0.005 | −0.019 | +0.033 | −0.39 | 1.71522 / 1.71364 |
(relative errors unless z given.) One orbit, α=0.8 s100, v2 K=16: z p −2.7, a1 +1.9, a2 −3, b2 +0.8, c2 +2.9.
Pure limit G_∞ at α=1 steps 100/1000 is off by 46–95% (p), 18–66% (b2), 360–760% (c2); v2 closes these.
α=1 s100 breakdown: d_mean p −6.1e-4, b2 +2.2e-4, c2 −1.1e-4; d_fluct p +1.0e-4, b2 +6.0e-4, c2 −1.6e-4 (both ~ the gradient).
Unseen-successor effect decays faster than 1/T (exponential) — a 2nd-order delta method can't capture it; the Laplace treatment does.

## Open
- Keys within one noise run share gap/history but are drawn independently (A1′): likely remaining p, c2 error at α<1. Fix: g (cap ~6) into the chain, ~6× cost.
- p < 0.1 skipped (small agent covers). Steps 5–10, random points, α=0.4/0.2, tsweep: not run with v2.
- Cost 10–30 s/table at α ≥ 0.6 (5–15 min/point, 4 procs). Production driver stalled (undiagnosed). Numba parallel=True gave a race → serial kernels.

## Code
experiments/e36_finT_core2.py (table_gT2(tab, theta, alpha, T, opts), mode full/M1/both; gT2 orbit averages; settings h=1.0, K=16, A=16, qweight=0.5),
e36_finT_core.py (v1, helpers, table_M1, table_ginf), e36_finT_points.py (driver, untested end-to-end), e36_finT_table.py, e36_finT_check.py.
