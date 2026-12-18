# limA — T → ∞ population gradient field G_∞(θ; P, α), no sampling
(Report of the limA agent, saved by the main session.)

**Bottom line.** Limit G_∞ for all five numbers as covariance formulas + deterministic engine, evaluated at all 100 test points.
Validated: exact derivative of L_∞ (FD 1e-11); independent limB agrees at all 55 common points (median 6e-7, worst 0.7%);
simulated T-sweep converges to it like c/T; per-orbit match to the sim per-table data (χ²/dof ≈ 1 after 1/T extrapolation).
At T = 100 the pure limit is only qualitatively right (a2, b2 signs right, ~30% gaps; p and c2 late in training wrong in sign/size).

## 1. Objects (exact)
- 1296 tables reduce to **39 closed classes** up to relabelling (sizes 2,3,4); per table G = Σ_c a_c G(c), a_c = absorption prob. from uniform first signal.
- Layer 1 deep in the sequence: N = Σ_{d≥1} e^{-pd} e_{x_{t-d}}[S], r = N/D, D = e^{a1}(𝒢 − 1ᵀN) + 1ᵀN, 𝒢 = 1/(e^p − 1).
  Layer-1 covariance law [exact]: ∂_p r = −Cov_{A1}(d, e_x)[S], ∂_{a1} r = −m_ν r, m_ν = e^{a1}(𝒢 − 1ᵀN)/D (layer-1 noise mass).
- Key law κ = stationary law of (z_k, r_k) (z_k = last signal before the key). Query: (z,r) ~ κ, x = noise w.p. 1−α or successor s w.p. αP(z,s);
  z' = state after x; signal target y ~ P(z',·) w.p. α.
- u = b2 σ e_x + c2 r; A_u(k) ∝ κ(k) e^{⟨u,r_k⟩}; Φ_u(y) = E_{A_u}[P(z_k,y)] (exact: key emission independent of r_k given z_k);
  n_a = (1−α)e^{a2}/(α + (1−α)e^{a2}) (same for every query); w = 1/((1−n_a)Φ_u(y) + b_s).

## 2. The limit
F[y] = (1−n_a)Φ_u(y) (signal y), n_a/4 (each noise y).
L_∞ = −(1−α) log(n_a/4 + b_n) + α E[−log((1−n_a)Φ_u(y) + b_s)] + log(1 + 4b_s + 4b_n).

$$G_{a_2}=n_a(1-n_a)\Big[\alpha\,\mathbb E[w\,\Phi_u(y)]-\frac{1-\alpha}{n_a+4b_n}\Big]$$
$$G_{b_2}=-\alpha(1-n_a)\,\mathbb E\big[w\,\sigma\,\mathrm{Cov}_{A_u}(P(z_k,y),\,r_k[x])\big]$$
$$G_{c_2}=-\alpha(1-n_a)\,\mathbb E\big[w\,\mathrm{Cov}_{A_u}(P(z_k,y),\,\langle r,r_k\rangle)\big]$$
$$G_{p}=-\alpha(1-n_a)\,\mathbb E\big[w\,\mathrm{Cov}_{A_u}(P(z_k,y),\,c_2\langle\partial_p r,r_k\rangle+\langle u,\partial_p r_k\rangle)\big]$$
$$G_{a_1}=+\alpha(1-n_a)\,\mathbb E\big[w\,\mathrm{Cov}_{A_u}(P(z_k,y),\,c_2 m_\nu\langle r,r_k\rangle+m_{\nu,k}\langle u,r_k\rangle)\big]$$

Every vote = weight × attention-covariance of the hit with a key feature. In the limit, noise targets train only a2; layers 1–2 are trained
by signal targets (incl. post-noise queries through c2 r_q). Gating [exact]: b2 = c2 = 0 ⇒ u = 0 ⇒ G_p = G_a1 = 0. α = 1 [exact]: G_a1 = G_a2 = 0.

## 3. Proof sketch [proved (sketch); rate asymptotic]
Assumptions: p > 0, θ fixed, b_s > 0 (b_n > 0 if α < 1), chain absorbed a.s.
(1) (z_t, N_t) Markov, N → e^{-p}(N + e_x) contraction ⇒ unique stationary law, geometric forgetting.
(2) bounded scores ⇒ key averages converge to κ-expectations uniformly on compact u (ergodic theorem; Cesàro covers periodic classes at α=1).
(3) f_i − F(u_i) → 0, dominated convergence. (4) finite-T gradient = smooth bounded function of finitely many key averages ⇒ G_T → G_∞.
(5) Rate [asymptotic]: O(1/i) per query (nearby keys, ratio bias, variance at 2nd order, transient) ⇒ G_T = G_∞ + O(1/T);
constant ~ mixing time max(1/p, H = 1+|a1|/p, chain relaxation) — not computed. At p = 0 ⇒ the known lnT/T behaviour.

## 4. Computation [numerical; deterministic]
Signal-event enumeration per class: at each signal M = e^{-p}(e_z + N_before) updates M' = e^{-p}(ρ_g M + e_{z'}), ρ_g = e^{-p(g−1)},
gap g ~ Geom(α). Far past beyond K events replaced by exact conditional mean E[M|z] (linear solve), error O(e^{-2pK}) since 1ᵀM ≥ e^{-p}.
Keys N = e^{-p(d−1)}M, P(d) = α(1−α)^{d−1}, enumerated to (1−α)^{d_max} ≤ tol (covers the veto horizon and long noise runs exactly).
Gap tails / bins lumped by conditional means; atoms merged on a grid when over budget (mean-preserving). L, G exact on the atom set.
Lesson: a time-window version failed (G_a1 = 0 instead of 8e-5 at a1 ≪ 0: r = N/D is non-smooth after long noise runs).
Error estimate = |fine − base| between two resolutions — NOT a rigorous bound; under-covers at large |u| / small p
(limA−limB up to 68× stated error at random_18). Realistic accuracy ~1e-3 relative worst case, ~1e-6 absolute typical; limB's tighter settings are the better reference where they differ.

## 5. Checks
| check | result | status |
|---|---|---|
| analytic G vs FD of L_∞ | max diff 1e-11 (3 classes × 3 α) | exact identity |
| gating b2=c2=0 | G_p = G_a1 = 0 | exact |
| α = 1 | G_a1 = G_a2 = 0 | exact |
| p → 0: G_a2 vs −P_a(∞) | identical (α=0.6: 0.13968) | exact |
| closed form on line θ=(p,0,a2,0,0) | engine to 7 digits at 4 (α,p) | exact |
| G_b2/p as p → 0 | → −α³E[S] (α=0.6: −0.06147 vs −0.06148; α=1: −0.17582 vs −0.17583); G_c2 = o(p) | exact limit (numerical evidence) |
| T-sweep 6 θ, T=100…1600 | T·(G_T − G_∞) ~ const from T=200 (α=0.8 s20 b2: 0.54, .48, .45, .44, .43); A + c/T fits on T≥400 within 0.1–3% of G_∞ | numerical |
| per orbit (66) | Richardson 2G_1600 − G_800 vs theory: χ²/dof 0.63–1.50 all components, all tsweep θ; corr +1.000 for p, a1, b2, c2 | numerical, strong |
| limB, 55 points | median max-diff 5.6e-7; worst random_02 2.5e-4 (0.7%), traj_a0.2_s50 5.8e-5, traj_a0.2_s100 3e-5 | numerical |

## 6. Pure limit vs simulation at T = 100
| comp | traj sign / median gap | random sign / median gap |
|---|---|---|
| p | 0.80 / 0.91 | 0.80 / 0.29 |
| a1 | 1.00 / 0.32 | 0.89 / 0.39 |
| a2 | 1.00 / 0.13 | 1.00 / 0.26 |
| b2 | 1.00 / 0.30 | 0.80 / 0.18 |
| c2 | 0.72 / 0.81 | 1.00 / 0.04 |
Loss always ~0.02–0.05 below T=100. Good: early steps 2–10 at every α (10–30%). Breaks late (step ≥ 50): T=100 gradient ≈ 0 but G_∞ not
(α=0.4 s1000: G_b2 −1.9e-6 at T=100 vs −1.4e-3 limit) — the T=100 stationary point is not one of L_∞. α=0.2 s50: G_p +3.3e-3 at T=100 vs
−3.44e-2 limit; own sim confirms convergence (−0.0206/−0.0303/−0.0337 at T=200/400/800). Sparse noise: asymptotic regime starts ≫ T=100 (H ≈ 15).

## 7. Files
experiments/e36_limA_core.py (ginf(theta, alpha, ..., per_class) → dict(G, L, ...); class_eval; key_atoms; class_decomposition),
e36_limA_points.py, _compare.py, _pertable.py, _line.py, _simcheck.py, _conv.py.
runs/e36_field/limA/: ginf_points.json (100 ids → G, err, L, L_err), compare.json, pertable.json, line_check.json, simcheck_traj_a0.2_s50.json, logs/.
old_v1_* = superseded first pass (renamed). Cost: 1–15 min/θ for p ≲ 0.4 with large |u|; seconds for p ≳ 2.

## 8. Open issues
1. Error estimate not a rigorous bound. 2. O(1/T) rate only sketched; constant (~ mixing time) not computed; T=100 not asymptotic at p ≲ 0.1 or α = 0.2.
3. Pure limit doesn't predict where the late trajectory settles: c/T corrections (c ≈ 0.01–0.5) are as large as the gradient there (finT).
4. G_b2 ≈ −p α³E[S] for small p; with P_b(T) ≈ 2ln2 (lnT/T) α³E[S] at θ=0, suggests an "effective p" ≈ 2ln2·lnT/T (conjecture).
