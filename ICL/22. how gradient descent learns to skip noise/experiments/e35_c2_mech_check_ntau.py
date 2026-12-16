import sys, os, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES
from e35_c2_mech_theory import ntau_by_class
f = sys.argv[1]; d = np.load(f); v, ti = d['v'], d['ti']; T = int(f.split('_T')[1].split('_')[0])
TS = T // 2; hm = np.mean([1.0 / i for i in range(TS, T)])
En = np.array([sum(e for _, e, _ in ntau_by_class(t)) for t in TABLES])
print('mean_i 1/i * T =', hm * T)
print('sim  E[n_tau/i]*T =', v[:, 8].mean() * T, '  theory E[n_tau] * mean(1/i) * T =', En[ti].mean() * hm * T)
