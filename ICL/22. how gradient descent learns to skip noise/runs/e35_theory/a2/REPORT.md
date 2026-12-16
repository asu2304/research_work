# The $a_2$ pull at $\theta=0$: exact formula, sign theorem, $1/T$ law

Tag `a2`, 2026-12-16. (Report of the a2 theory agent, saved by the main session.)
Code: `experiments/e35_a2_exact.py` (exact DP, closed forms, simulation, certificates), `e35_a2_bruteforce.py` (enumeration check), `e35_a2_bound.py` (explicit bound), `e35_a2_perorbit.py` (1/T check per table), `e35_a2_cert100.py` (certificate at T=100). Raw outputs: `*.log`, `*.json`, `cert_T100.npz` in this folder.

## 0. Result in one box

Notation: $b=b_{\rm sig}=0.01$, $b_n=\frac{(1-\alpha)(1+4b)}{4\alpha}$, $g_s(x)=\frac{x}{x+b}$, $g_n(x)=\frac{x}{x+b_n}$, window $W=\{T/2,\dots,T-1\}$, $P_a=-\partial L/\partial a_2|_{\theta=0}$.
$G_n(\alpha)=\frac{\alpha}{\alpha+1+4b}$ (attention's share of a noise target's probability), $G_s(P)=\sum_y\pi_y g_s(\alpha\pi_y)$ (same for a signal target).

**Theorem.** For every one of the 1296 tables $P$ and every $\alpha\in(0,1)$:
1. **Exact finite-T formula.** $P_a(T)=\mathrm{mean}_{i\in W}[\mathcal N_i-\mathcal S_i]$ with $\mathcal N_i=(1-\alpha)\,\mathbb E[g_n(C/i)\,M/i]$, $\mathcal S_i=\alpha\sum_m \mathrm{Bin}(m;i,\alpha)(1-\frac mi)\,\mathbb E[\sum_{y\in S} g_s(N_y(m)/i)\,Q(Y_m,y)]$, where $(C,i-M-C,M)\sim\mathrm{Mult}(i;\frac{1-\alpha}4,\frac{3(1-\alpha)}4,\alpha)$, $Y_1\sim\mathrm{Unif}(S)$, $Y_{m+1}\sim P(Y_m,\cdot)$, $N_y(m)=\#\{l\le m:Y_l=y\}$, $Q=(1-\alpha)P+\alpha P^2$. Computable from $(P,\alpha)$ by an $O(T^2)$ DP; exact (matches full enumeration to $10^{-17}$).
2. **Limit and sharp sign.** $P_a(\infty)=\alpha(1-\alpha)[G_n-G_s]$ and $G_s\ge\frac{\alpha}{\alpha+4b}$, hence **$P_a(\infty)\le-\frac{\alpha^2(1-\alpha)}{(\alpha+1+4b)(\alpha+4b)}<0$**; equality exactly for the 87 tables with uniform stationary law on all 4 states. By hand.
3. **Every finite T, explicit.** For every table and T: **$P_a(T)\le\alpha(1-\alpha)[G_n-\Gamma_T]$**, $\Gamma_T=\sum_{k\ge1}[g_s(\frac kT)-g_s(\frac{k-1}T)]\,(1-\frac{8(k+\alpha)}{\alpha T})_+\ \to\ 1-\frac{8b}{\alpha}\ln(1+\frac{\alpha}{8b})>G_n$. By hand. Hence $P_a(T)<0$ for $T\ge T_0(\alpha)$, $T_0\le41+9/\alpha$ ($T_0=42$ at $\alpha=0.6$); at $T=100$ the bound alone covers **all tables and all $\alpha>0.110$** (every training $\alpha$).
4. **The finite-T statement cannot be "every $\alpha$"**: at fixed T the 81 tables with no self-loop ($\mathrm{tr}P=0$) have $P_a>0$ for $\alpha<\alpha^*(T)$; exact limit $\lim_{\alpha\to0}P_a/\alpha^2=\mathrm{mean}_{i\in W}\frac{i-1}{i}\big[\frac1{1+4b}-\frac{\mathrm{tr}P}{4}\frac{i}{1+bi}\big]$; $\alpha^*(100)\approx0.0023$ (< 0.23 signal tokens per context). The exact DP over all 1296 tables gives $P_a(100)<0$ at every grid $\alpha$ above that; the table average is negative for every $\alpha$ once $T\ge6$.
5. **$1/T$ law.** $P_a(T)=P_a(\infty)+\kappa\,\mathrm{mean}_W\frac1i+O(T^{-2})$, $\mathrm{mean}_W\frac1i=\frac{2\ln2}{T}+O(T^{-2})$, $\kappa$ closed form (Sec. 6) with five named mechanisms.

**Intuition (α=0.6, table average).** Lowering $a_2$ moves attention mass from noise keys (share $1-\alpha$) to signal keys (share $\alpha$); a noise target (prob $1-\alpha$) loses and a signal target (prob $\alpha$) gains at identical exchange rates $(1-\alpha)\alpha=\alpha(1-\alpha)=0.24$. So only attention's share of the target's probability matters: a noise target is rare and already **63% covered by the readout bias** ($G_n=0.366$); a signal target is common and **95% covered by attention** ($G_s=0.948$). Net $P_a=0.24\,(0.366-0.948)=-0.140$ (exact $T=\infty$: $-0.13968$; $T=100$: $-0.14177$).

## 1. The vote
At $\theta=0$ layer 2 is uniform over the $i$ keys; $f_i[y]$ = share of $y$ among keys, $n_i$ = noise share. Covariance law:
$$\text{vote}_i=g_y(f_i[y])\,(\nu(y)-n_i),\qquad g_y(f)=f/(f+b_y)=\partial\log(f+b_y)/\partial\log f.$$

## 2. Exact finite-T formula
Facts read off `e34.generate`: (I1) the signal/noise coin is i.i.d. Bernoulli($\alpha$) at every position, including before the first signal token, so $M\sim\mathrm{Bin}(i,\alpha)$ exactly; (I2) noise identities i.i.d. uniform, independent of everything; (I3) signal tokens in order form a P-chain $Y_1,Y_2,\dots$, $Y_1$ uniform, independent of the coins.
Noise targets: $(1-\alpha)\,\mathbb E[g_n(C/i)M/i]$, 1-D sum over $C\sim\mathrm{Bin}(i,\frac{1-\alpha}4)$ with $\mathbb E[M|C]=(i-C)\frac{4\alpha}{3+\alpha}$.
Signal targets: given $M=m$, $n_i=1-m/i$; $\Pr(x_{i+1}=y\mid\text{keys})=\alpha Q(Y_m,y)$; $m=0$ contributes 0.
Algorithm: fold the $(i,m)$ sums into $W[m,c]=\mathrm{mean}_i\,\mathrm{Bin}(m;i,\alpha)(1-\frac mi)\,g_s(c/i)$; per $y$, forward DP on $p_m(s,c)=\Pr(Y_m=s,N_y(m)=c)$. $O(16T^2)$ per table; 66 relabelling orbits (within-orbit spread $2\times10^{-17}$). 0.5 s at $T=100$, 5 s at 562, 3 min at 3162.
Exactness: full enumeration ($5.4\times10^5$ sequences at $T=6$, $3.3\times10^6$ at $T=7$): |brute − DP| ≤ 7e-17; all 66 orbits at α=0.95, T=6: ≤ 2.4e-17.

## 3. $T\to\infty$ and the sharp sign
$C/i\to\frac{1-\alpha}4$, $M/i\to\alpha$, $N_y(m)/m\to\pi_y$ a.s.; $\mathbb E_M P^M=((1-\alpha)I+\alpha P)^i\to\Pi$ geometrically even for the 3 periodic tables; dominated convergence. $g_n(\frac{1-\alpha}4)=\alpha/(\alpha+1+4b)$ exactly by the choice of $b_n$.
Reducible tables: $G_s=\sum_c a_c\sum_y\pi^c_y g_s(\alpha\pi^c_y)$; in this family two classes force two 2-state classes with $\pi=(\frac12,\frac12)$ (3 tables), so the per-sequence limit is never random. Taxonomy: 651 irreducible on 4 states (84 uniform-π aperiodic, 3 uniform-π periodic, 564 non-uniform), 642 with transient states (432 with a 3-state class, 210 with a 2-state class), 3 with two classes.
Sign (Engel form of Cauchy–Schwarz), class of size $k$:
$$G_s=\sum\frac{\alpha\pi_y^2}{\alpha\pi_y+b}\ge\frac{\alpha(\sum\pi_y)^2}{\sum(\alpha\pi_y+b)}=\frac{\alpha}{\alpha+kb}\ge\frac{\alpha}{\alpha+4b}>\frac{\alpha}{\alpha+1+4b}=G_n.$$

| α | $G_n$ | $G_s$ avg | $P_a(\infty)$ avg | bound = max over tables |
|---|---|---|---|---|
| 0.2 | .1613 | .8604 | −.11186 | −.10753 |
| 0.4 | .2778 | .9241 | −.15512 | −.15152 |
| 0.6 | .3659 | .9479 | −.13968 | −.13720 |
| 0.8 | .4348 | .9603 | −.08408 | −.08282 |
| 0.95 | .4774 | .9663 | −.02322 | −.02290 |

## 4. Every finite T: explicit bound
**Lemma N (noise ceiling).** $\mathcal N_i\le\alpha(1-\alpha)G_n$: $g_n$ increasing and $\mathbb E[M|C]$ decreasing in $C$ (Chebyshev association) gives $\le\alpha\,\mathbb E g_n(C/i)$; Jensen (concave $g_n$) gives $\le G_n$.
**Lemma C (counting, pathwise).** $\#\{m: N_{Y_{m+1}}(m)<k\}\le4k$ and $\#\{m: N_{Y_{m+2}}(m)<k\}\le4(k+1)$.
**Lemma E (exposure identity).** $\sum_i\mathrm{Bin}(m;i,\alpha)(1-\frac mi)=\frac{1-\alpha}{\alpha}$ ($\binom im\frac{i-m}{i}=\binom{i-1}m$, negative binomial).
**Lemma L (layer cake).** $g_s(N/i)\ge g_s(N/T)=\sum_{k\le N}\Delta_k$.
Assembly gives $\mathrm{mean}\,\mathcal S\ge\alpha(1-\alpha)\Gamma_T$. $\Gamma_\infty=1-\frac1t\ln(1+t)$, $t=\alpha/8b$; $>G_n$ for all $\alpha\le1$ iff (sufficient) $b<0.0538$.

| α | .01 | .05 | .1 | .2 | .4 | .6 | .8 | .95 |
|---|---|---|---|---|---|---|---|---|
| $G_n$ | .0095 | .0459 | .0877 | .1613 | .2778 | .3659 | .4348 | .4774 |
| $\Gamma_\infty$ | .0577 | .2232 | .3513 | .4989 | .6416 | .7147 | .7602 | .7848 |
| $T_0$ | 893 | 195 | 108 | 66 | 48 | 42 | 41 | 41 |

The bound proves $P_a<0$ for all tables at α>0.340 (T=50), α>0.110 (T=100), α>0.048 (T=200), α>0.0089 (T=1000).

## 5. The small-$\alpha T$ exception
With $\alpha T\ll1$ the context holds 0 or 1 signal tokens; a signal target matches the single signal key only via a self-loop.

| T | tr P | DP (α=1e-6) | formula |
|---|---|---|---|
| 6 | 0 | +0.71047 | +0.71047 |
| 100 | 0 | +0.94771 | +0.94811 |
| 100 | 1 | −9.48202 | −9.48178 |

| T | 6 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|
| tables ever >0 | 405 | 405 | 81 | 81 | 81 | 81 |
| $\alpha^*$ | .325 | .153 | .042 | .0075 | .0023 | .00086 |
| $\alpha^*T$ | 1.95 | 1.53 | .84 | .37 | .23 | .17 |
| table avg ever >0 | no | no | no | no | no | no |

Certificate at T=100 (all 1296 tables, α step 0.0025 on [0.0025, 0.9975] + 24 log points below): positive only for α ≤ 0.00219 and only on the 81 zero-trace tables. On [0.01, 0.9975]: max over tables of $P_a/(\alpha^2(1-\alpha))=-0.620$.

## 6. The $1/T$ law
$T\,(P_a(T)-P_a(\infty))\to2\ln2\,\kappa$. Second-order delta method for the lazy chain $P_\alpha=(1-\alpha)I+\alpha P$; facts: $\sum_k(P_\alpha^k-\Pi)=(Z-\Pi)/\alpha$, $(Z-\Pi)P=D$, $(Z-\Pi)Q=D+\alpha(\Pi-P)$. With $a_y=\alpha\pi_y$, $p=\frac{1-\alpha}4$:
$$\kappa=\underbrace{\alpha(1-\alpha)p\big[\tfrac12(1-p)g_n''(p)-g_n'(p)\big]}_{\kappa_N}-\sum_y\alpha\pi_y(1-\alpha)\Big[g_s'(a_y)\big(B_y+D_{yy}+\alpha(\pi_y-P_{yy})-\alpha\pi_y\big)+\tfrac12g_s''(a_y)\sigma_y^2\Big],$$
$B_y=(uZ)_y-\pi_y$ (burn-in, $u$ uniform), $\sigma_y^2=a_y(1-a_y)+2a_yD_{yy}$.

| α | κ | $\kappa_N$ | burn-in | memory | curvature | displacement | 2 ln2 κ |
|---|---|---|---|---|---|---|---|
| .2 | +.2658 | −.0356 | −.0142 | +.0008 | −.2692 | −.0188 | +.368 |
| .4 | +.0218 | −.1239 | −.0045 | +.0020 | −.1267 | −.0166 | +.030 |
| .6 | −.1683 | −.2390 | −.0018 | +.0018 | −.0590 | −.0117 | −.233 |
| .8 | −.3365 | −.3641 | −.0006 | +.0011 | −.0220 | −.0061 | −.467 |
| .95 | −.4529 | −.4588 | −.0001 | +.0003 | −.0045 | −.0015 | −.628 |

Per-table check, $\max T^2|\text{exact}-P_\infty-\kappa\,\mathrm{mean}(1/i)|$ at T=316/562/1000/1778: α=0.2: 45.8/47.9/46.8/45.5; α=0.6: 6.9/6.2/5.9/5.7; α=0.95: 11.4/13.6/14.5/15.0 (flat ⇒ κ right per table).

## 7. Theory vs exact vs simulation (table average)
Stratified simulation (every table exactly k times).

| α | T | $P_a(\infty)$ | asym1 | exact DP | sim (s.e.) | z |
|---|---|---|---|---|---|---|
| .2 | 100 | −.11186 | −.108148 | −.105833 | −.105816 (2.7e-4) | +0.06 |
| .4 | 100 | −.15512 | −.154815 | −.154018 | −.153581 (3.0e-4) | +1.48 |
| .6 | 100 | −.13968 | −.142030 | −.141775 | −.141992 (2.8e-4) | −0.77 |
| .8 | 100 | −.08408 | −.088778 | −.088859 | −.088986 (2.3e-4) | −0.55 |
| .95 | 100 | −.02322 | −.029547 | −.029618 | −.029342 (1.3e-4) | +2.14 |
| .2 | 562 | −.11186 | −.111203 | −.111150 | −.111405 (1.1e-4) | −2.27 |
| .4 | 562 | −.15512 | −.155065 | −.155048 | −.154886 (1.3e-4) | +1.29 |
| .6 | 562 | −.13968 | −.140095 | −.140090 | −.140048 (1.2e-4) | +0.36 |
| .8 | 562 | −.08408 | −.084910 | −.084915 | −.084888 (9.6e-5) | +0.27 |
| .95 | 562 | −.02322 | −.024342 | −.024384 | −.024335 (5.3e-5) | +0.94 |
| .2 | 3162 | −.11186 | −.111743 | −.111741 | −.111704 (6.6e-5) | +0.57 |
| .4 | 3162 | −.15512 | −.155109 | −.155109 | −.155144 (7.5e-5) | −0.47 |
| .6 | 3162 | −.13968 | −.139754 | −.139753 | −.139775 (7.1e-5) | −0.31 |
| .8 | 3162 | −.08408 | −.084226 | −.084226 | −.084159 (5.8e-5) | +1.17 |
| .95 | 3162 | −.02322 | −.023422 | −.023423 | −.023452 (3.1e-5) | −0.91 |

χ² = 18.4 / 15 dof. Re-runs of the two ~2σ cells: α=.95,T=100 (k=128): z=+0.07; α=.2,T=562 (k=48): z=+0.95. At α=1, $P_a=0$ exactly.

## 8. Status
| claim | status |
|---|---|
| vote formula | exact (covariance law; autograd-verified) |
| finite-T formula + DP | exact; enumeration agrees to 1e-17 |
| $P_a(\infty)$, a.s. per sequence | proved (SLLN + dominated convergence) |
| sharp bound on $P_a(\infty)$ + equality case | proved by hand |
| explicit finite-T bound | proved by hand (Lemmas N, C, E, L) |
| $T_0$ values | scalar formula on a grid (float64) |
| α→0 limit | by hand; matches DP |
| $\alpha^*(T)$; $P_a(100)<0$ above it | exact DP on grids, float64 |
| κ | delta method (mixing cited); verified per table; remainder $O(T^{-2})$ numerically |

## 9. Caveats
- "P_a<0 for every table and every α∈(0,1)" is false at fixed T (Sec. 5); true asymptotically for every α, and for every $T\ge T_0(\alpha)\le41+9/\alpha$. The exception needs αT ≲ 0.2–2 and tables without self-loops.
- Explicit bound ~40× loose in αT. κ has no rigorous error constant. Certificates are float64, not interval arithmetic.
