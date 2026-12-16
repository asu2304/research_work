"""E35-a2 -- the explicit (table-free) finite-T bound
     P_a(T) <= alpha(1-alpha) [ G_n(alpha) - Gamma_T(alpha) ]   for EVERY table and EVERY T,
     G_n = alpha/(alpha+1+4b),  Gamma_T = sum_{k>=1} [g(k/T) - g((k-1)/T)] * (1 - 8(k+alpha)/(alpha T))_+,  g(x)=x/(x+b),
     Gamma_T -> Gamma_inf = 1 - (8b/alpha) ln(1 + alpha/(8b)).
Reports T0(alpha) (bound negative for every T >= T0, checked up to 2e5), alpha_lo(T) (bound negative for alpha >= alpha_lo),
and checks the alpha -> 0 limit formula of the exact pull for the zero-trace tables."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
B = 0.01
g = lambda x: x / (x + B)
Gn = lambda a: a / (a + 1 + 4 * B)
Ginf = lambda a: 1 - (8 * B / a) * np.log1p(a / (8 * B))

def Gamma(T, a):
    k = np.arange(1, T + 1)
    return float(((g(k / T) - g((k - 1) / T)) * np.clip(1 - 8 * (k + a) / (a * T), 0, None)).sum())

if __name__ == '__main__':
    res = dict(T0={}, alpha_lo={}, Ginf={})
    for a in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]:
        Ts = np.unique(np.r_[np.arange(2, 3000), np.geomspace(3000, 2e5, 400).astype(int)])
        ok = np.array([Gamma(int(T), a) > Gn(a) for T in Ts])
        bad = Ts[~ok]
        T0 = int(bad.max() + 1) if len(bad) else 2
        res['T0'][a] = T0; res['Ginf'][a] = (float(Ginf(a)), float(Gn(a)))
        print(f'alpha {a:6.3f}  G_n {Gn(a):.4f}  Gamma_inf {Ginf(a):.4f}  T0 {T0:6d}  alpha*T0 {a*T0:6.2f}')
    for T in (50, 100, 200, 562, 1000, 3162):
        al = np.linspace(1e-3, 1 - 1e-6, 20000)
        ok = np.array([Gamma(T, a) > Gn(a) for a in al])
        lo = float(al[~ok].max()) if (~ok).any() else 0.0
        res['alpha_lo'][T] = lo
        print(f'T {T:5d}: explicit bound proves P_a < 0 (all tables) for alpha > {lo:.4f}  (grid 2e4 pts; alpha T = {lo*T:.1f})')
    json.dump(res, open(os.path.join(HERE, '..', 'runs', 'e35_theory', 'a2', 'bound.json'), 'w'), indent=1)
    # alpha -> 0 limit of the exact pull / alpha^2:  mean_i (i-1)/i [1/(1+4b) - tr(P)/4 * i/(1+b i)]
    import e35_a2_exact as E
    from e34_formula_vs_simulation import TABLES
    for T in (6, 20, 100):
        for ti in (696, 0):
            P = E.Pmat(TABLES[ti]); a = 1e-6
            ex = (E.noise_part(a, T)[0] - E.signal_part(P[None], a, T)[0]) / a ** 2
            I = E.window(T)
            lim = np.mean((I - 1) / I * (1 / (1 + 4 * B) - np.trace(P) / 4 * I / (1 + B * I)))
            print(f'alpha->0, T {T}, table {ti} (tr P = {np.trace(P)}):  exact P_a/alpha^2 at alpha=1e-6 {ex:+.5f}   limit formula {lim:+.5f}')
