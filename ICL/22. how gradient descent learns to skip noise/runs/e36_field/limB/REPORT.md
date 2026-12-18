# limB — T → ∞ gradient field by a backward signal tree (no sampling); independent check of limA
(Report of the limB agent, saved by the main session; condensed.)

## Summary
- G_∞ for 93/100 ids in ginf_points.json (missing: five traj_*_s2 (p = 0.072, tree too large), a0.6_s5, a0.8_s5 (still running:
  PIDs 2224509, 2956934 → re-run e36_limB_merge.py, e36_limB_compare.py)).
- vs limA: max diff 2.5e-4 (random_02, p = 0.32, 0.66% of G_p); p ≥ 0.9: max 1.9e-5, median ~1e-6; relative ≤ 1.7e-3 except random_02.
- vs simulation, tsweep extrapolated (T = 400, 800, 1600): all 30 components within 1% except G_p α=0.8 s1000 (2%); 29/30 within the two
  extrapolation models ±2 s.e. Per orbit (66): corr ≥ 0.996, slope 0.95–1.025 (p, a1, b2, c2).
- θ = 0: G_a2 = −P_a(∞) exactly (0.111859 / 0.139680 / 0.084079 at α = 0.2/0.6/0.8); other components 0 (gating; b2, c2 ~ lnT/T).
- Checks: FD vs autograd 1.1e-9; gating exact; α = 1 ⇒ G_a1 = G_a2 = 0 (3e-18); a1 = 0 transfer operator vs tree ≤ 2e-13.

## Layer 1 (exact)
λ = e^{−p}, η = e^{a1}; s_1 = last signal (distance d_1), older signals s_m at relative depth Δ_m; s_1 ~ π, gaps i.i.d. Geom(α),
s_{m+1} ~ Q(s_m,·) (reversed chain). ρ_t = (e_{s1} + A)/(κ_{d1} + (1−η)(1 + 1ᵀA)), A = Σ_{m≥2} λ^{Δ_m} e_{s_m}, κ_d = ηλ^{1−d}/(1−λ).
Cliff at κ ≈ 1 ⇔ d* = 1 + (|a1| + ln(1−λ))/p (horizon H of proof 7).

## Layer 2 limit (asymptotic)
Φ(u) = E_c[e^{⟨u,ρ_c⟩}(αP(s_1,·), (1−α)e^{a2})], F = Φ/1ᵀΦ, u = b2 σ_q e_{x_q} + c2 ρ_c;
G_θ = −E_q[w_q Cov_{A_q}(1[x_k = y], ∂_θ s_qk)], w_q = 1/(F_q[y] + b_y). (Same field as limA.)

## Closed forms
- Perfect layer 1: ζ = α/(α + (1−α)e^{a2}), ω_{s'} = π_{s'} exp(b2 1[s'=x_q] + c2 1[s'=s]), W = ω/1ᵀω, m = WᵀP.
  G_a2 = ζ(1−ζ)[α E(m_y/(ζm_y + b)) − (1−α)/(1−ζ+4b_n)]; G_b2 = −α² E[ζ W_v (P(v,y) − m_y)/(ζm_y + b)];
  G_c2 = −α(1−α)E_noise[ζ W_s(P(s,y) − m_y)/(ζm_y+b)] − α² E_signal[same]; G_p = G_a1 = 0.
  G_a2^perf within 0.1% of full at localised points; G_b2 1–33%; G_c2 6–60% (sensitive to corrections).
- First corrections (numerical): G_a1 ≈ −Σ_d α(1−α)^{d−1} g_d(1−g_d) ΔL'(g_d), g_d = 1/(1+κ_d−η); G_p ≈ (|a1|/p) G_a1 − α e^{−p} R_rec.
  α=0.4 s1000: G_a1 9.88e-5 vs 9.94e-5; G_p terms +9.7e-4 / −9.9e-4 nearly cancel (engine −1.7e-4).
- a1 = 0: exact transfer operator V_ℓ(s) = (1−α)V_{ℓ+1}(s) + α Σ Q(s,s') e^{(1−λ)λ^{ℓ−1}u_{s'}} V_{ℓ+1}(s').
- p ≤ 0: G_b2 = G_c2 = G_p = G_a1 = 0; G_a2 = ζ(1−ζ)[α Σ π_y²/(ζπ_y + b) − (1−α)/(1−ζ+4b_n)]. Field jumps at p = 0⁺ in G_p
  (θ = (p,0,−1,2,1.5), α = 0.6: G_p −0.038, −0.068, −0.076 at p = 1, 0.5, 0.4; 0 at p = 0).

## Engine
experiments/e36_limB_engine.py ginf(theta, alpha, per_orbit, bound, eps, hA, hC): backward tree, closure by exact conditional mean
(bound |ρ_true − ρ|₁ ≤ 4λ^{Δ+1}/(1−λ)), d_1 summed explicitly, grid merging, ρ linearised for exact autograd gradient. Fine−coarse ≤ 1e-8 (p ≥ 1),
≤ 7e-5 at p ≈ 0.3. Cost 3–30 s (p ≳ 2) to hours (p ≈ 0.3). Closed forms: e36_limB_closed.py. Checks: e36_limB_checks.py.

## Open
Small p (< 0.2) not computed; no proved rate for the limit; §corrections numerical; limA−limB strong-veto difference (≤ 1e-3 rel., hypothesis:
limA's window start E[N|z] is first-order wrong on the cliff); no rigorous bound on G.
