"""
E36 small -- direct finite-difference check of H at T = 100 against SIMULATION (verification only).
Common random numbers: the same stratified sequences (every table k times) are evaluated at
theta0 +- eps e_b; column b of H = E[(g(theta0+eps e_b) - g(theta0-eps e_b)) / (2 eps)], s.e. stratified.
Model: e36_sim_grad.seq_losses (the sim agent's implementation of src/five.py, any T).

Usage: python e36_small_fdcheck.py ALPHA P K [eps]     -> runs/e36_field/small/fdcheck_a{ALPHA}_p{P}.json
"""
import json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e34_formula_vs_simulation import generate, TABLES
from e36_sim_grad import per_seq_grad
import e36_small_points as SP

torch.set_num_threads(4)
NT = len(TABLES)

if __name__ == '__main__':
    alpha, p, K = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    eps = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    T = 100
    rng = np.random.default_rng(12345)
    tid = np.tile(np.arange(NT), K)
    acc = np.zeros((NT, 5, 5)); acc2 = np.zeros((NT, 5, 5)); cnt = np.zeros(NT)
    g0acc = np.zeros((NT, 5))
    t0 = time.time()
    bs = 2592
    for s in range(0, len(tid), bs):
        tb = tid[s:s + bs]
        x = generate(len(tb), T, alpha, rng, tables=TABLES[tb])
        cols = []
        for b in range(5):
            eb = eps / 25 if b == 0 else eps          # p acts on scale 1/T: much smaller step
            e = np.zeros(5); e[b] = eb
            gp, _ = per_seq_grad(np.r_[p, 0, 0, 0, 0] + e, x, alpha, 'cpu')
            gm, _ = per_seq_grad(np.r_[p, 0, 0, 0, 0] - e, x, alpha, 'cpu')
            cols.append((gp - gm) / (2 * eb))
        Hs = np.stack(cols, 2)                       # (B, 5 rows=grad comp, 5 cols=direction)
        np.add.at(acc, tb, Hs); np.add.at(acc2, tb, Hs ** 2); np.add.at(cnt, tb, 1)
        print(f'  {s + len(tb)}/{len(tid)}  {time.time() - t0:.0f}s', flush=True)
    m = acc / cnt[:, None, None]
    v = (acc2 / cnt[:, None, None] - m ** 2) * cnt[:, None, None] / np.maximum(cnt - 1, 1)[:, None, None]
    Hsim = m.mean(0); se = np.sqrt((v / cnt[:, None, None]).sum(0)) / NT
    G, H, L, sz = SP.base(alpha, round(p, 6))
    Hth = SP.avg(H, sz)
    z = (Hth - Hsim) / np.where(se > 0, se, np.nan)
    print('H theory\n', np.round(Hth, 6)); print('H sim (FD)\n', np.round(Hsim, 6)); print('se\n', np.round(se, 6))
    print('z\n', np.round(z, 2))
    json.dump(dict(alpha=alpha, p=p, K=K, eps=eps, H_theory=Hth.tolist(), H_fd=Hsim.tolist(), se=se.tolist(),
                   z=np.nan_to_num(z).tolist(), note='rows = gradient component, cols = FD direction; '
                   'FD bias O(eps^2) (third derivative)'),
              open(os.path.join(SP.OUT, f'fdcheck_a{alpha}_p{p}.json'), 'w'), indent=1)
