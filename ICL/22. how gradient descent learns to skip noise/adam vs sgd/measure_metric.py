"""
How does plain GD on the FULL model move the five numbers?

Full GD (logit entries w):  dw = -eta * grad_w L.  The read-off theta = R(w) is linear, so
    d theta_k = -eta * R_k(grad_w L).
Moving along the five-number direction E_k (unit theta_k embedded in the full matrices) has slope
    g_k = <grad_w L, E_k>  (= dL/d theta_k of the five-number model, by the chain rule).
So in five-number coordinates full GD is   d theta_k = -(eta / N_k) * g_k   with
    N_k = g_k / R_k(grad_w L)        ("effective group size": how many entries share the push).
If N_k is roughly constant along training, full-model GD = five-number GD with per-parameter
lr eta/N_k, and the five-number theory covers GD too.

Measured at the saved weight snapshots of the full-model GD and Adam runs.
Writes metric.json.   usage: python measure_metric.py cuda:2
"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))
import five as M, f18
from train import five_from_full, embed_five

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:2')
NSEQ = 5000
out = {}
E = []
for k in range(5):
    e = torch.zeros(5); e[k] = 1.0
    W1, W2 = embed_five(e)
    E.append(((W1 / M.SQ).to(dev), (W2 / M.SQ).to(dev)))      # logit units
for tag in ('full_sgd_lr30', 'full_adam_lr1'):
    for a in (0.4, 0.6, 0.8, 1.0):
        d = np.load(os.path.join(HERE, 'runs', tag, f'traj_x_{M.afmt(a)}.npz'))
        tr = M.load(a, 'train'); x, y = tr['x'][:NSEQ].to(dev), tr['y'][:NSEQ].to(dev)
        rows = []
        for s, W1r, W2r in zip(d['snap_steps'], d['W1'], d['W2']):
            if s == 0:
                continue
            w1 = torch.tensor(W1r / M.SQ, device=dev, requires_grad=True)   # logits
            w2 = torch.tensor(W2r / M.SQ, device=dev, requires_grad=True)
            L = f18.ce(w1 * M.SQ, w2 * M.SQ, x, y, a)
            g1, g2 = torch.autograd.grad(L, (w1, w2))
            g = np.array([float((g1 * E[k][0]).sum() + (g2 * E[k][1]).sum()) for k in range(5)])
            Rg = five_from_full(g1 * M.SQ, g2 * M.SQ, a)          # read-off of the gradient (logits)
            with np.errstate(divide='ignore', invalid='ignore'):
                N = np.where(np.abs(Rg) > 1e-12, g / Rg, np.nan)
            rows.append(dict(step=int(s), g=g.tolist(), Rg=Rg.tolist(), N=N.tolist()))
        med = np.nanmedian(np.array([r['N'] for r in rows]), 0)
        out[f'{tag}_{a}'] = dict(rows=rows, N_median=med.tolist())
        print(tag, a, 'N_k median over snapshots (p,a1,a2,b2,c2):', np.round(med, 2), flush=True)
        for r in rows[::8]:
            print('   step', r['step'], 'N', np.round(r['N'], 2))
json.dump(out, open(os.path.join(HERE, 'metric.json'), 'w'), indent=1)
