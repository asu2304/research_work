"""
E36 small -- summary of the exact H(0) (table-averaged, T=100) per alpha, its eigen-structure, and the
skip-seed ratios  H[a1,b2] / ((1-alpha) P_b),  H[a1,c2] / (2 (1-alpha) P_c)   (P = -G(0) = the pulls).
Also H(theta0) at the trajectory p values (how the couplings grow with p).  Reads the cached base_*.npz.
Writes runs/e36_field/small/hessian_summary.json
"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e36_small_points as SPT
out = {}
for f in sorted(glob.glob(os.path.join(SPT.OUT, 'base', 'base_a*.npz'))):
    d = np.load(f); a = float(d['alpha']); p = float(d['p'])
    G, H, L = SPT.avg(d['G'], d['sizes']), SPT.avg(d['H'], d['sizes']), float(SPT.avg(d['L'], d['sizes']))
    Pb, Pc = -G[3], -G[4]
    ev, evec = np.linalg.eigh(H)
    rec = dict(alpha=a, p=p, G=G.tolist(), H=H.tolist(), L=L, eig=ev.tolist(), eigvec=evec.T.tolist(),
               skip_b=H[1, 3] / ((1 - a) * Pb) if a < 1 else None,
               skip_c=H[1, 4] / (2 * (1 - a) * Pc) if a < 1 else None,
               pb_over_Pb=H[0, 3] / G[3])
    out[f'a{a}_p{p:.4f}'] = rec
    np.set_printoptions(precision=5, suppress=False, linewidth=150)
    print(f'alpha={a} p={p:.4f}  L={L:.5f}  G={G}')
    print('  H=\n', H)
    print('  eig', np.round(ev, 5), ' most negative eigvec', np.round(evec[:, 0], 3))
    if a < 1:
        print(f"  skip seed: H[a1,b2]/((1-a)P_b) = {rec['skip_b']:.4f}   H[a1,c2]/(2(1-a)P_c) = {rec['skip_c']:.4f}"
              f"   H[p,b2]/G_b2 = {rec['pb_over_Pb']:.2f}")
json.dump(out, open(os.path.join(SPT.OUT, 'hessian_summary.json'), 'w'), indent=1)
