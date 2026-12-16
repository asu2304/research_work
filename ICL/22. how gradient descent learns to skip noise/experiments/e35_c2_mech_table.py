"""final check table: all decomposition runs, 'all tables' rows, T x P, theory asymptotic and first-order-corrected (F)."""
import sys, os, math, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES
from e35_c2_mech_theory import exact_all, c_parts_table
from e35_c2_mech_tables import Lcoef_table
from e35_c2_mech_finite import tau_term
D = os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_mech', 'sim')
ex = exact_all(); res = {}
for f in glob.glob(os.path.join(D, 'decomp_a*_T*_s*.npz')):
    a = float(f.split('decomp_a')[1].split('_T')[0]); T = int(f.split('_T')[1].split('_')[0])
    d = np.load(f); res.setdefault((a, T), []).append((d['v'], d['ti']))
print('alpha     T      N | sim T*P_c        F(sim)   N(sim)  rest(sim) | F_asym  F_1st   N_th    L_th  | th_asym th_1st')
for (a, T) in sorted(res):
    v = np.concatenate([r[0] for r in res[(a, T)]]); ti = np.concatenate([r[1] for r in res[(a, T)]]); n = len(v)
    m = v.mean(0) * T; se = v.std(0) * T / math.sqrt(n); TS = T // 2
    hm = np.mean([T / i for i in range(TS, T)]); hl = np.mean([T * math.log(i) / i for i in range(TS, T)])
    C = np.array([c_parts_table(p, a) for p in ex]); L = np.array([Lcoef_table(t, a) for t in TABLES])
    Fa, F1 = tau_term(a, T)
    Nt = hm * C[:, 1].mean(); Lt = hl * L.mean()
    rest = m[3] + m[4] + m[5]
    print(f'{a:4.1f} {T:6d} {n:6d} | {m[0]:+.5f}({se[0]:.5f}) {m[1]:+.5f} {m[2]:+.5f} {rest:+.5f} | {Fa:+.5f} {F1:+.5f} {Nt:+.5f} {Lt:+.5f} | {Fa+Nt+Lt:+.5f} {F1+Nt+Lt:+.5f}')
