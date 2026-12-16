"""E35-a2 -- exact certificate at the training length T=100: P_a for all 66 orbits (= all 1296 tables) on the alpha grid
0.0025:0.0025:0.9975 plus a fine log grid near 0; saves the full matrix and reports the max of P_a/(alpha^2(1-alpha))."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e35_a2_exact as E
from e34_formula_vs_simulation import TABLES
T = int(sys.argv[1]) if len(sys.argv) > 1 else 100
reps, sizes, _ = E.orbits(); Ps = np.stack([E.Pmat(TABLES[r]) for r in reps]); tr = np.trace(Ps, axis1=1, axis2=2)
al = np.r_[np.geomspace(1e-4, 0.0025, 25)[:-1], np.arange(0.0025, 0.99751, 0.0025)]
R = np.array([(E.noise_part(a, T)[0] - E.signal_part(Ps, a, T)) / (a * a * (1 - a)) for a in al])
np.savez(os.path.join(E.OUT, f'cert_T{T}.npz'), alpha=al, R=R, reps=reps, sizes=sizes)
avg = (R * sizes).sum(1) / sizes.sum()
for lo in (0.0025, 0.01, 0.1):
    m = al >= lo - 1e-12
    print(f'T={T}, alpha in [{lo}, 0.9975]: max over tables of P_a/(a^2(1-a)) = {R[m].max():+.4f} (alpha {al[m][R[m].max(1).argmax()]:.4f});'
          f' table-average max {avg[m].max():+.4f}')
pos = R >= 0
print('positive cells: alphas', np.unique(al[pos.any(1)]).round(5).tolist(), ' traces of those tables', np.unique(tr[pos.any(0)]).tolist(),
      ' #tables', int(sizes[pos.any(0)].sum()))
