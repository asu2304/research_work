"""E35-a2 -- per-orbit check of the 1/T expansion: exact DP vs P_inf + kappa * mean_W(1/i), at two T,
so that a wrong kappa for one table type (transient / two-class / periodic) cannot hide in the table average."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e35_a2_exact as E
from e34_formula_vs_simulation import TABLES
alpha = float(sys.argv[1]); Ts = [int(t) for t in sys.argv[2].split(',')]
reps, sizes, _ = E.orbits()
Ps = np.stack([E.Pmat(TABLES[r]) for r in reps])
pinf = np.array([E.p_inf(P, alpha)[0] for P in Ps]); kap = np.array([E.kappa(P, alpha) for P in Ps])
out = dict(alpha=alpha, reps=reps.tolist(), sizes=sizes.tolist(), pinf=pinf.tolist(), kappa=kap.tolist())
for T in Ts:
    ex = E.noise_part(alpha, T)[0] - E.signal_part(Ps, alpha, T)
    hw = np.mean(1.0 / E.window(T))
    out[str(T)] = ex.tolist()
    rem = ex - (pinf + kap * hw)
    print(T, 'max|T(exact-Pinf)|', np.abs(T * (ex - pinf)).max(), ' max|T^2 (exact - Pinf - kappa*mean(1/i))|', np.abs(T * T * rem).max(), flush=True)
json.dump(out, open(os.path.join(E.OUT, f'perorbit_{alpha}.json'), 'w'))
