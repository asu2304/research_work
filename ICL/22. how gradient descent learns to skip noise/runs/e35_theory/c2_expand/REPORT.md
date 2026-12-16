# c2_expand — leading asymptotics of the c2 pull at θ = 0
(Report of the c2 expansion agent, saved by the main session.)

Scripts (F22/experiments): `e35_c2_expand_theory.py` (formulas, exact mean-field recursion `exact_MF`, batched `beta_functional`, `mechanisms`), `e35_c2_expand_exact.py` (exact rational table averages), `e35_c2_expand_grid.py` (α grid), `e35_c2_expand_sim.py` (simulation with control variate), `e35_c2_expand_table.py` (comparison table).
Data (runs/e35_theory/c2_expand): `grid_coefficients.json`, `exact_c1_c2.json`, `exactMF_vs_asym.json`, `sim_a*_T*_s7.json`, `sim_vs_theory_table.md`, `launch.sh`, `logs/`.

## 1. Result
For every table with one closed class (1293/1296), 0 < α < 1 (checked numerically at α = 1):

    T·P_c(T) = Γ · T·avg_i(H_{i−1}/i) + β · T·avg_i(1/i) + O(ln²T/T)
             = Γ·[2ln2(lnT+γ_E) − ln²2] + 2ln2·β + o(1),     avg over i ∈ [T/2, T).

β and Γ are linear in the token score r(x)=μ_x/(μ_x+b_x); split r = r_N + (1−r_N)σ − τ − ε^R:
- **M1 transient keys (+, proved):** β = α²‖π‖²N_tr, N_tr = ¼·1ᵀ(I−P_TT)⁻¹1 = expected number of transient signal tokens (independent of α). Tokens emitted before the chain enters its closed class never return as targets, and their labels have no overlap with the query.
- **M2 noise displaces signal mass, minus key-0 self-label (−, proved):** β = −(1−r_N)(1−α)α²(‖π‖²−¼).
- **M3 bias smoothing (O(b_sig), either sign):** Γ = −α²Σ_y ε_y C'_y, C'_y = Σ_s π_s²D(s,y), ε_y = b/(απ_y+b): the b_sig remainder of the b2 log term (the rest cancels by D1 = 0). Its β part has a matrix formula.

Leading term as b_sig → 0: T·P_c → 2ln2·α²[‖π‖²N_tr − (1−α)/(1+α)(‖π‖²−¼)]; table average in exact rationals 2ln2·α²[239/1728 − (1−α)/(1+α)·8403761/85377600] = 0.0040 (α=0.2), 0.0567 (α=0.6), 0.1917 (α=1).

## 2–5. Derivation (summary)
- Notation: y = x_{i+1}, a_j = 1[x_j=y]; query histogram h_i = f_i. μ_s = απ_s (signal), μ_n = (1−α)/4; w̄_y = 1/(μ_y+b_y). State-before-token chain on {0,1,2,3,∅}, Q̃ = αP̃ + (1−α)I; emission matrices M_φ(s,s') = αP̃(s,s')φ(s') + (1−α)δ_{ss'}φ̄_N, e_φ = M_φ1; A = Q̃ − Π, Z̃ = (I−A)⁻¹, δ = δ_∅ − π.
- **Step 1 (freeze query side, error O(ln²i/i²)):** E vote_i = M_i + R_i, M_i = E[Cov_{j<i}(r(x_j), G_j)], g(x) = μ_x·1[x∈S], G_j = (1/j)Σ_{k<j} g(x_k), G_0 = g(x_0) — the b2 pull with both labels replaced by fixed scalar scores. Sketch + numerics, not a written proof.
- **Step 2 (exact):** Piece A − Piece B; `exact_MF` computes M_i exactly by an O(T) forward moment recursion.
- **Step 3 (proved for 0<α<1):** M_i = (Γ H_{i−1} + β)/i + O(ln i/i²), β = Burn0 + Burn1 − Hγ − γ_0 − Γ − Γ', with Γ = πM_g̃Z̃e_r̃, Hγ = ∫₀¹ πM_g̃Z̃A(I−zA)⁻¹e_r̃ dz, Burn0 = E[r̃(x_0)g̃(x_0)], Burn1 = ∫₀¹ δ(I−zA)⁻¹M_g̃(I−zA)⁻¹e_r̃ dz, γ_0 = πe_{r̃g̃}, Γ' = πM_r̃Z̃e_g̃.

## 6. Closed forms and sign
- M1 proof: stationary covariances vanish on transient states; a transient x_j implies all earlier signal tokens transient ⇒ g(x_k)=0 for k<j ⇒ β_M1 = ḡ·Σ_j Pr(x_j∈T) = α²‖π‖²N_tr. Verified to 1e-15; table average at α=1 exactly 239/1728.
- M2 proof: σ_j independent of the past and both step types preserve π ⇒ γ_ℓ=γ'_ℓ=Burn1=Γ=0; γ_0 = (1−r_N)(1−α)α²‖π‖² (noise lowers F and removes signal mass from later labels); Burn0 = (1−r_N)(1−α)α²/4 (x_0 uniform). ⇒ β_M2 = −(1−r_N)(1−α)α²(‖π‖²−¼) ≤ 0.

| α | E Γ | E β_M1 | E β_M2 | E β_M3 | E β |
|---|---|---|---|---|---|
| 0.2 | 3.55e-5 | 0.00553 | −0.00264 | −0.00026 | 0.00263 |
| 0.6 | 1.47e-4 | 0.04979 | −0.00899 | −0.00131 | 0.03950 |
| 1.0 | 2.64e-4 | 0.13831 | 0 | −0.00314 | 0.13517 |

- 87 doubly-stochastic transient-free tables: M_i ≡ 0 exactly (|iM_i| < 2e-15).
- Table average, b→0 (proved): c1 = E[‖π‖²N_tr] = 239/1728, c2 = E[‖π‖²−¼] = 8403761/85377600 (over single-class tables, each weight 1/1296), c1 − c2 = 2553623/64033200 > 0.
- Table average, b=0.01 (numerical, 200 α in [0.001,1]): E β > 0, E Γ > 0; min E β/α³ = 0.135; for α ≥ 0.2 |E β_M3| ≤ 0.088·E[β_M1+β_M2]. No interval certificate.
- Per table: FALSE. α=0.6: 602 tables have β<0 (all transient-free); tables with negative T·P_c: 564 (T=100), 540 (1e3), 396 (1e4), 228 (∞); α=1: 132, 156, 180, 180. Negative tables contribute −0.0017 of E β = 0.0395 at α=0.6.
- Two-class tables (3): P_c = 0 exactly (exchangeability given the class).

## 7. Checks
Exact mean-field vs closed form, table-averaged i·M_i:

| α | i=100 | i=1e3 | i=5e3 | i=2e4 | asymptote |
|---|---|---|---|---|---|
| 0.2 | 0.00092 | 0.00249 | 0.00284 | 0.00297 | 0.00301 |
| 0.6 | 0.03005 | 0.03886 | 0.04038 | 0.04090 | 0.04104 |
| 1.0 | 0.11550 | 0.13383 | 0.13674 | 0.13769 | 0.13794 |

Simulation vs theory (T·values):

| α | T | N | raw T·P_c | T·E[vote−cv] | MF + diff | exact MF | asymptote |
|---|---|---|---|---|---|---|---|
| 0.2 | 300 | 60000 | 0.0020 (0.0001) | −0.00020 (0.00005) | 0.0020 | 0.0022 | 0.0040 |
| 0.2 | 1000 | 20000 | 0.0029 (0.0002) | −0.00011 (0.00005) | 0.0031 | 0.0033 | 0.0040 |
| 0.2 | 3000 | 6000 | 0.0032 (0.0005) | −0.00003 (0.00006) | 0.0037 | 0.0037 | 0.0041 |
| 0.2 | 10000 | 2000 | 0.0053 (0.0008) | +0.00005 (0.00006) | 0.0040 | 0.0040 | 0.0041 |
| 0.6 | 300 | 60000 | 0.0446 (0.0008) | −0.00291 (0.00020) | 0.0449 | 0.0478 | 0.0561 |
| 0.6 | 1000 | 20000 | 0.0552 (0.0016) | −0.00119 (0.00021) | 0.0518 | 0.0530 | 0.0562 |
| 0.6 | 3000 | 6000 | 0.0499 (0.0029) | −0.00056 (0.00025) | 0.0546 | 0.0551 | 0.0564 |
| 0.6 | 10000 | 2000 | 0.0596 (0.0056) | +0.00027 (0.00027) | 0.0565 | 0.0562 | 0.0567 |
| 1.0 | 300 | 60000 | 0.1632 (0.0022) | −0.00932 (0.00029) | 0.1641 | 0.1734 | 0.1900 |
| 1.0 | 1000 | 20000 | 0.1851 (0.0044) | −0.00323 (0.00027) | 0.1807 | 0.1839 | 0.1901 |
| 1.0 | 3000 | 6000 | 0.1884 (0.0080) | −0.00111 (0.00029) | 0.1869 | 0.1880 | 0.1904 |
| 1.0 | 10000 | 2000 | 0.2042 (0.0167) | +0.00015 (0.00031) | 0.1901 | 0.1900 | 0.1909 |

## 8. Status
| step | status |
|---|---|
| covariance law, f = h, Piece A − B, `exact_MF` | exact |
| Step 1 (freeze query side) | sketch + numerics |
| Step 3 expansion + matrix formulas | proved 0<α<1; checked vs exact recursion incl. α=1 |
| M1, M2 closed forms and signs; Γ closed form | proved |
| table average > 0 as b → 0 | proved (exact rationals) |
| table average > 0 at b = 0.01 | numerical grid only |
| per-table positivity | false |
| two-class tables P_c = 0 | proved |

## 9. Open
Step 1 with explicit constants; interval certificate for E β(α) at b=0.01; sign of the O(ln²T/T²) term for the 87 doubly-stochastic tables; T=100 sign (exact DP, c2_exact).
