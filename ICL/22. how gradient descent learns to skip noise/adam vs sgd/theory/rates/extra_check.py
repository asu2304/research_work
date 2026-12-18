"""
Two extra checks for rates_lemma.tex.

(1) Symmetry structure of the b2 / c2 gradient blocks on full GD (finite sample, so symmetry is only
    approximate): fit the 4x8 block [signal-query rows] x [r-slot columns] by
        [ d I + o (J - I) | e J ]
    and report d, o, e, the gauge check d + 3o + 4e (should be ~0), and the fraction of the block's
    squared norm NOT explained by the fit (the symmetry-breaking residual).
(2) Full GD's p seen through the gauge-fixed PROJECTION read-off
        p_proj(W1) = <W1_pos, Ebar_p> / ||Ebar_p||^2 ,  Ebar_p = row-centred ramp -(i-j) over reachable keys,
    versus the near-field read-off used in train.py, at the saved snapshots.
Writes extra_check.json.   usage: python extra_check.py cuda:0
"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
AVS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, AVS); sys.path.insert(0, os.path.join(os.path.dirname(AVS), 'src'))
import five as M, f18
from train import five_from_full

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
V, VS, T, D1 = M.V, M.VS, M.T, M.V + M.T
RUN = os.path.join(AVS, 'runs')


def Ebar_p():
    E = np.zeros((T, T))
    for i in range(1, T):
        d = i - np.arange(i)
        E[i, :i] = -(d - d.mean())
    return E


EB = Ebar_p(); NB = float((EB ** 2).sum())


def sym_fit(Gb):
    """Gb (4, 8): rows = signal query feature, cols = r-slots 0..7"""
    S, Nn = Gb[:, :VS], Gb[:, VS:]
    d = S.diagonal().mean(); o = (S.sum() - S.trace()) / 12; e = Nn.mean()
    fit = np.concatenate([o * np.ones((4, 4)) + (d - o) * np.eye(4), e * np.ones((4, 4))], 1)
    return dict(d=float(d), o=float(o), e=float(e), gauge=float(d + 3 * o + 4 * e),
                resid=float(((Gb - fit) ** 2).sum() / (Gb ** 2).sum()), N_sym=float(3 / (1 + e / d)))


if __name__ == '__main__':
    out = dict(proj_norm=NB)
    for a in (0.4, 0.6, 0.8, 1.0):
        dd = np.load(os.path.join(RUN, 'full_sgd_lr30', f'traj_x_{M.afmt(a)}.npz'))
        tr = M.load(a, 'train'); x, y = tr['x'][:5000].to(dev), tr['y'][:5000].to(dev)
        rows = []
        for s, W1r, W2r in zip(dd['snap_steps'], dd['W1'], dd['W2']):
            W1 = W1r / M.SQ
            r = dict(step=int(s), p_proj=float((W1[V:, V:] * EB).sum() / NB),
                     p_near=float(five_from_full(torch.tensor(W1r), torch.tensor(W2r), a)[0]))
            if s in (1, 10, 100, 1000, 3000):
                w1 = torch.tensor(W1r, device=dev); w2 = torch.tensor(W2r, device=dev, requires_grad=True)
                L = f18.ce(w1, w2, x, y, a)
                G2, = torch.autograd.grad(L, w2); G2 = G2.double().cpu().numpy()
                r['B'] = sym_fit(G2[:VS, D1:D1 + V]); r['C'] = sym_fit(G2[D1:D1 + VS, D1:D1 + V])
                print(f'a={a} step {s:5d} p_near {r["p_near"]:.3f} p_proj {r["p_proj"]:.4f} | B', {k: round(v, 6) if abs(v) > 1e-3 else float(f'{v:.2e}') for k, v in r['B'].items()},
                      '| C resid', round(r['C']['resid'], 4), 'N_sym', round(r['C']['N_sym'], 3), flush=True)
            rows.append(r)
        out[str(a)] = rows
        print(f'a={a} final p_near {rows[-1]["p_near"]:.3f} p_proj {rows[-1]["p_proj"]:.4f}', flush=True)
    json.dump(out, open(os.path.join(HERE, 'extra_check.json'), 'w'), indent=1)
