"""compare decomposition sims with theory: per term, overall and by table class (T* = T x mean; theory = mean_i(T/i) x c)"""
import sys, os, math, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES
from e35_c2_mech_theory import exact_all, c_parts_table
from e35_c2_mech_tables import Lcoef_table
from e35_c2_mech_classes import NTRANS, UNIF
D = os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_mech', 'sim')
rows = []
for f in sorted(glob.glob(os.path.join(D, 'decomp_a*_T*_s*.npz'))):
    a = float(f.split('decomp_a')[1].split('_T')[0]); T = int(f.split('_T')[1].split('_')[0])
    d = np.load(f); v, ti = d['v'], d['ti']; TS = T // 2
    hm = np.mean([T / i for i in range(TS, T)]); hl = np.mean([T * math.log(i) / i for i in range(TS, T)])
    ex = exact_all()
    C = np.array([c_parts_table(p, a) for p in ex]); L = np.array([Lcoef_table(t, a) for t in TABLES])
    for name, m in [('all', np.ones(len(ti), bool)), ('ntrans>0', NTRANS[ti] > 0), ('ntrans=0', NTRANS[ti] == 0),
                    ('ntrans=0,unif', (NTRANS[ti] == 0) & UNIF[ti])]:
        n = m.sum(); mu = v[m].mean(0) * T; se = v[m].std(0) * T / math.sqrt(n)
        th_tau = hm * C[ti[m], 0].mean(); th_N = hm * C[ti[m], 1].mean(); th_L = hl * L[ti[m]].mean()
        print(f'a={a} T={T:5d} {name:14s} n={n:6d} | RB {mu[0]:+.4f}({se[0]:.4f}) th {th_tau+th_N+th_L:+.4f} | '
              f'tau {mu[1]:+.4f}({se[1]:.4f}) th {th_tau:+.4f} | Nb {mu[2]:+.4f}({se[2]:.4f}) th {th_N:+.4f} | '
              f'Cb {mu[4]:+.4f} Cf {mu[5]:+.4f}({se[5]:.4f}) Nf {mu[3]:+.4f} | thL {th_L:+.4f}')
