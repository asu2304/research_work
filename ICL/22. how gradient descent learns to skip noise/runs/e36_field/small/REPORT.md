# small — expected gradient in early training (T=100), no sampling
(Report of the "small" agent, saved by the main session; condensed. Data: runs/e36_field/small/.)

## Status
- EXACT: G and H at any θ0 = (p,0,0,0,0), all p ≥ 0 (incl. H(0)); per orbit → exact 1296-table average.
- Early-step estimate "linp" = exact in p, linear in (a1,a2,b2,c2): G_a2, G_b2, G_c2 within 1% at steps 0–2; G_p, G_a1 1–10% off at steps 1–2 (second order in b2,c2).
- "e2" = exact in (p, a2): G_a2 exact (|z| ≤ 1.1), improves G_p/G_a1.
- Plain Taylor at θ = 0 fails from step 2 (radius in p ~ 1/T: step 2 has pT ≈ 7). Never expand in p.
- Second-order (third-derivative) code checked vs brute force to 1e-17; T=100 values still running (PIDs 2957065/6/7, 2972322 → small/{second,e2}/; rerun `e36_small_points.py compare`).

## Method (exact)
At θ0 = (p,0,0,0,0): layer 2 uniform (f = key histogram, w = 1/(k/N + b_y)); layer 1 deterministic geometric average, affine running state
R_{t+1} = ρ_t R_t + κ_t e_{x_t}; ∂_p r_t = −(DR_t − d̄_t R_t), DR_{t+1} = ρ_t(DR_t + R_t) + κ_t e_{x_t}; ∂_{a1} r_t[S] = −ν̄_t r_t[S].
Per query: ℓ_a = −w Cov_A(φ, s^a);  ℓ_ab = −w[Cov_A(φ, s^ab) + κ3(φ, s^a, s^b)] + w² Cov_A(φ,s^a) Cov_A(φ,s^b), φ_j = 1[x_j = y].
Score directions: s^{a2} = ν_j, s^{b2} = σ_i r_j[x_i], s^{c2} = ⟨r_i, r_j⟩_S, s^{pb2} = σ_i g_j[x_i], s^{a1b2} = −σ_i ν̄_j r_j[x_i],
s^{pc2} = ⟨g_i,r_j⟩ + ⟨r_i,g_j⟩, s^{a1c2} = −(ν̄_i + ν̄_j)⟨r_i,r_j⟩. Gating: H_pp = H_pa1 = H_pa2 = H_a1a1 = H_a1a2 = 0.
All integrands = w^m × polynomials in running statistics (455 monomials) → exact moment DP m_t[μ,z,k] by sparse matrices.
Checks: brute force over all sequences + autograd (T=4,5): G, H, L ≤ 4e-17; third derivatives ≤ 7e-17; vs earlier e35/e26 codes at T=100: 2e-17;
FD-from-simulation H(0) at α=0.6: all 25 entries |z| ≤ 1.3.

## Accuracy of linp (relative error vs sim)
| α | step | p | a1 | a2 | b2 | c2 |
|---|---|---|---|---|---|---|
| 0.2 | 1 | 1.6% | 6% | 0.2% | 0.1% | 1.6% |
| 0.2 | 2 | 9% | 10% | 0.6% | 0.1% | 0.5% |
| 0.6 | 2 | 3% | 2% | 0.9% | 0.1% | 0.3% |
| 0.8 | 2 | 1.1% | 9% | 2.2% | 0.1% | 0.2% |
| 1.0 | 2 | 0.5% | – | – | 0.1% | 1.1% |
Step 5: b2 1.4%, c2 2–5%, p 4–22%, a1 4–25%, a2 ≤ 19%. Step 10: fails (outside radius; crossover θ ≈ 0.3–0.5 → use the T→∞ field).

## H(0) (table average, T=100)
| α | H_pb2 | H_pc2 | H_a1b2 | H_a1c2 | H_a2a2 | H_b2b2 | H_b2c2 | H_c2c2 |
|---|---|---|---|---|---|---|---|---|
| 0.2 | −1.917e-3 | −5.24e-4 | 9.48e-5 | −1.17e-5 | 2.563e-2 | −2.3e-5 | −8.6e-7 | −4.9e-7 |
| 0.4 | −1.082e-2 | −2.42e-3 | 5.89e-4 | 1.25e-4 | 9.527e-2 | −6.3e-5 | 7.8e-6 | 1.4e-5 |
| 0.6 | −2.728e-2 | −4.61e-3 | 1.186e-3 | 3.95e-4 | 1.3052e-1 | −4.6e-5 | 7.1e-5 | 8.7e-5 |
| 0.8 | −5.135e-2 | −6.62e-3 | 1.258e-3 | 5.11e-4 | 1.0427e-1 | 8.8e-5 | 2.54e-4 | 2.56e-4 |
| 1.0 | −8.308e-2 | −8.23e-3 | 0 | 0 | 0 | 2.74e-4 | 5.99e-4 | 4.96e-4 |
Meaning: step 0 G = (0,0,+,−,−) ⇒ a2 down, b2, c2 up. Step 1: G_p = H_pb2 b2 + H_pc2 c2 < 0 ⇒ p up (recency); G_a1 > 0 ⇒ a1 down (veto).
Skip seed: H_a1b2 ≈ (1−α) P_b (ratio 0.70, 0.89, 0.97, 1.03 at α = 0.2…0.8). θ = 0 is a saddle: most negative eigenvalue ≈ H_pb2,
eigenvector ≈ (p + b2)/√2 — the recency/induction positive feedback.

## Code
e36_small_engine.py (run(p, alpha, T, TS, tables)), e36_small_engine2.py (exact in p, a2; 'second' mode), e36_small_points.py (traj / compare),
e36_small_refine.py, e36_small_hessian.py, e36_small_bruteforce.py, e36_small_fdcheck.py. Cost 3–7 min/base point; engine2 ~13 min/point.
