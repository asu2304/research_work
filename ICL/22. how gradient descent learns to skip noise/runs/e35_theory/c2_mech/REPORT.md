# c2_mech: why P_c = -dL/dc2 > 0 at theta = 0
(Report of the c2 mechanism agent, saved by the main session. Check table: check_table.txt.)

> **Correction (main session, 2026-12-16):** B below includes the 3 two-class tables, whose pull is exactly 0
> (exchangeability; simulated T·P_c = −0.0005 ± 0.0006 at α=0.6, T=300, vs −0.032 predicted by M2). The M2 term
> applies only to one-closed-class tables (start law = uniform ≠ π). Correct average: B = 8403761/85377600,
> A − B = 2553623/64033200 (c2_expand). The final write-up uses the c2_expand constants.

## Result
The c2 pull at θ=0 is **not** an induction signal: the b2-type lag term cancels. What survives at order 1/T are two start-up / causal-mask effects:

    P_c = (2 ln2/T)·c(P,α) + (2 ln2 lnT/T)·L(P,α) + o(1/T)
    c = α²[ |π|²·E n_τ  −  (1−g_N)(1−α)(|π|² − 1/4) ] + c_b,     g_N = α/(α+1+4b_sig)

- **(F) Forgotten tokens (≥ 0, the engine).** n_τ = number of transient signal tokens a sequence ever emits; E[n_τ;C] = u_τᵀ(I−P_ττ)⁻¹h_C (u = 1/4). 642/1296 tables have transient states. The closed class is absorbing, so a key holding a transient token has a past with no class tokens at all (exact lemma) ⇒ its overlap ⟨f,h_j⟩_S is zero, and that token never returns as a target. Raising c2 only removes mass from tokens that will never recur.
- **(N) Noise keys (≤ 0, small brake).** Strict mask: a key does not see its own token but every later key does, so a noise key's past holds slightly more signal than average and c2 slightly favours noise keys: +(1−α)α²|π|²/i in E[U_N]. Key 0 sees itself (h_0 = e_{x_0}), so a noise key 0 has an all-noise past: −(1−α)α²/(4i). Net (1−α)α²(|π|² − 1/4) ≥ 0 (Cauchy–Schwarz), entering the pull with weight −(1−g_N), because b_noise absorbs that share of every noise-target gradient.
- **L, c_b (b_sig remainders).** L = −α² b Σ_y G_y/(απ_y+b), G_y = Σ_s π_s² D(s,y): the only survivor of the b2-type lnT/T term (table average 3.7e-4 at α=1). c_b ≈ −0.004 at α=1 (measured only).

**Sign (exact rationals over the 1296 tables, sympy):** A = E[|π|² n_τ] = 239/1728, B = E|π|² − 1/4 = 6339877/64033200.
E_tab c = α²[A − (1−g_N)(1−α)B] ≥ α²(A−B) = α²·10066267/256132800 ≈ 0.0393 α² > 0 for every α ∈ (0,1].
**Per table the sign is not fixed:** at α=1, c = |π|²E n_τ = 0 exactly for the 654 tables with no transient states; for α<1, 711 tables have c<0 as α→0 (no transient states, non-uniform π). Only the table average (what training sees) is guaranteed positive.

## Derivation
- **R1 (exact).** At θ=0, h_i = f_i. vote = U_Y/(f_Y+b_Y), U_y = Σ_s f_s X(s,y) = f_y⟨f, ĥ^(y) − h̄⟩_S (ĥ^(y) = mean past of keys holding y, h̄ = mean past of all keys).
- **R2 (exact, Rao–Blackwell).** Replace 1[Y=y] by q_y = Pr(x_{i+1}=y | x_≤i). Check: 1.3300(65)e-3 vs 1.3306(66)e-3.
- **R3 (exact unigram identity).** Σ_y U_y = 0 ⇒ E vote = E Σ_y (q_y/(f_y+b_y) − 1)U_y. At b=0: Σ_y (q_y − f_y)⟨f,ĥ^(y)⟩_S — c2 is rewarded iff tokens under-represented relative to the true next-token law sit on keys whose past resembles the query's. Finite-sample form of D1 = 0 (weights on D(s,y) are π_s², so the cancellation runs over targets y, not states s).
- **R4 (exact split by token role).** T_τ (weight −1), T_Nb = −(1−g_N)U_N, T_Nf, T_Cb (b_sig), T_Cf (fluctuation/recency); sum = vote to ~1e-17.
- **(F):** T_τ = f_τ⟨f,h̄⟩_S − ε, 0 ≤ ε ≤ f_τ² (exact); ⟨f,h̄⟩_S → α²|π|².
- **(N):** exact identity E U_N = (1/i)Σ_j Cov(ν_j,⟨f,h_j⟩) − Cov(f_N,⟨f,h̄⟩), evaluated by linear response in the stationary chain.
- Brief's candidates: M1 cancels by R3 (only L survives, 1–2%); M2 is o(1/T) (T·T_Cf: −0.0013 → −0.0005 → ~0); M3 real but harmful sign, mostly cancelled by key 0 = term (N); M4: at α=1 the whole 1/T coefficient is (F).

## Checks (T·P_c, simulation mean (s.e.) vs asymptotic theory)
| α \ T | 100 | 1000 | 3000 | 10000 | theory |
|---|---|---|---|---|---|
| 0.2 | .00106(8) | .00341(23) | .00360(25) | .00382(39) | .0044 |
| 0.6 | .0314(10) | .0514(16) | .0492(29) | .0587(24) | .0583 |
| 1.0 | .1310(13) | .1827(44) | .1892(80) | .1929(60) | .1950 |

- Term by term (α=0.6, T=1000): F .0650 vs .0691 asymptotic / .0639 first-order; N −.0131 vs −.0125; by class (no transient states) N −.0057 vs −.0050.
- Key-0 ablation (α=0.6, T=300): T·E U_N = .0178(17) vs .0197; with h_0 = 0: .0682(18) vs .0697.
- T=100 below the asymptote: transient tokens deplete class mass in f and h̄. First-order correction α²|π|²{E n − E n²(1+H_i)/(αi)}/i: α=1 .1302 vs .1364; α=0.6 .032 vs .042; fails at α=0.2, T=100 (n/(αi) not small), sign still positive (.0011).

## Status
- Exact: R1–R4, Lemma F with ε bound, the E U_N identity, A, B, A>B.
- Asymptotic only: O(ln i/i²) remainders for (F),(N) (ergodic limit + linear response; could be made rigorous with b2 §11b Tools 1–4); T_Cf, T_Nf = o(1/i) (order of magnitude + measurement); c_b measured only.
- Open: exact T=100 value (see c2_exact agent).

## Files (experiments/)
e35_c2_mech_decomp.py (instrumented exact decomposition), e35_c2_mech_theory.py (c(P,α), exact A, B), e35_c2_mech_finite.py (first-order finite-size), e35_c2_mech_key0.py (key-0 ablation), e35_c2_mech_table.py / e35_c2_mech_compare.py (check tables), e35_c2_mech_tables.py (L), e35_c2_mech_classes.py, e35_c2_mech_sim.py, e35_c2_mech_split.py, e35_c2_mech_check_ntau.py. Sim output: runs/e35_theory/c2_mech/sim/.
