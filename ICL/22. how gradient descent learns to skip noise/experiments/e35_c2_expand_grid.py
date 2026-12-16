"""
E35 c2_expand -- the asymptotic coefficients Gam(alpha), beta(alpha) (b_sig = 0.01) and the three mechanisms,
table-averaged (1296 tables, the 3 two-class tables contribute exactly 0), on an alpha grid; per-table minima.
    T * P_c(T) = Gam * T*avg_i(H_{i-1}/i) + beta * T*avg_i(1/i) + O(ln^2 T / T)
usage: python3 e35_c2_expand_grid.py NPOINTS
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e35_c2_expand_theory import batch_objects, mechanisms, TABLES, two_class

OUT = os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_expand')
if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    keep = [t for t in TABLES if not two_class(t)]
    alphas = np.unique(np.r_[np.geomspace(1e-3, 0.05, n // 4), np.linspace(0.05, 1.0, n - n // 4 + 1)])
    rows = []
    t0 = time.time()
    for a in alphas:
        o = batch_objects(keep, float(a))
        m = mechanisms(o)
        n2 = (o['pi'][:, :4] ** 2).sum(1)
        row = dict(alpha=float(a))
        for k, v in m.items():
            row[k + '_Gam'] = float(v['Gam'].sum() / 1296)
            row[k + '_beta'] = float(v['beta'].sum() / 1296)
        tot = m['total']
        row['min_beta_table'] = float(tot['beta'].min()); row['frac_beta_neg'] = float((tot['beta'] < 0).mean())
        row['min_Gam_table'] = float(tot['Gam'].min()); row['frac_Gam_neg'] = float((tot['Gam'] < 0).mean())
        row['frac_beta0_neg'] = float((m['M1_transient']['beta'] + m['M2_displacement']['beta'] < -1e-15).mean())
        rows.append(row)
        print(json.dumps(row), f'{time.time()-t0:.0f}s', flush=True)
    json.dump(rows, open(os.path.join(OUT, 'grid_coefficients.json'), 'w'), indent=1)
