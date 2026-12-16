"""E28b -- rounding check: recompute the e28 coefficients of two shapes in 80-bit and compare with float64."""
import numpy as np, sys
from e28_bernstein_dp import table_coeffs
from e26_exact_pull_dp import all_shapes
sh = all_shapes()
for j in (13, 40):
    a = table_coeffs(sh[j][0]); b = table_coeffs(sh[j][0], dt=np.longdouble)
    for name, x, y, ab in (('Cs', a[0], b[0], a[1]), ('Cn', a[2], b[2], a[3])):
        rel = (np.abs(x.astype(np.longdouble) - y) / np.maximum(ab, 1e-300)).max()
        print(j, name, 'max |f64 - f80| / abs-sum =', float(rel), flush=True)
