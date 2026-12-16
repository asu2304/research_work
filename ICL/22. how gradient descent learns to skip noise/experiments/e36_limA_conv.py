"""E36 limA: resolution-convergence test of the atom representation on single classes."""
import sys, time, json, numpy as np
from e36_limA_core import *
mats, W = class_decomposition()
ci = int(sys.argv[1]) if len(sys.argv) > 1 else 5
P = mats[ci]
pts = [(0.6, (3.748, -21.83, -4.95, 11.596, 6.093)), (0.2, (0.366, -5.179, -3.159, 4.318, 4.137)),
       (0.6, (0.315, -0.3, -0.475, 0.469, 0.457)), (0.8, (3.404, -7.614, -2.966, 6.391, 3.049))]
for a, th in pts:
    print(a, th, flush=True)
    for h, hr, bud, tol in [(0.02, 0.02, 4000, 1e-6), (0.01, 0.01, 8000, 1e-6), (0.005, 0.005, 16000, 1e-7),
                            (0.0025, 0.0025, 32000, 1e-8)]:
        t = time.time()
        o = class_eval(P, a, np.array(th), h=h, hr=hr, budget=bud, tol=tol)
        print(f'  h={h} hr={hr} bud={bud} tol={tol}', np.array2string(o['G'], precision=7), round(o['L'], 7),
              o['n_atoms'], o['L_window'], o['merged'], round(time.time() - t, 1), flush=True)
