"""Constants of the delay proposition, from autograd at theta = (0, 0, a2, 0, 0) on the full train set.
  P_k   = -dL/dtheta_k              (initial pulls; P_p = P_a1 = 0 exactly by gating)
  H     = d^2 L / dtheta dtheta     (5x5 Hessian)
  kappa_b = -H[p,b2] = -U^(p),  kappa_c = -H[p,c2] = -W^(p);  lam_b = -H[a1,b2] = -U^(a1), lam_c = -H[a1,c2]
Writes ../constants.json.   usage: python constants.py cuda:X
"""
import json, os, sys
import torch
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src'))
import five as M
dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cpu')
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = {}
for alpha in (0.4, 0.6, 0.8, 1.0):
    tr = M.load(alpha, 'train'); x, y = tr['x'].to(dev), tr['y'].to(dev)
    b = M.readout_bias(alpha, dev); ntr = x.shape[0] * (M.T - M.TS)
    res = {}
    for a2 in (0.0, -0.5, -1.0, -2.0, -3.0, -4.0, -5.0):
        th = torch.tensor([0., 0., a2, 0., 0.], device=dev, dtype=torch.float32, requires_grad=True)
        g = torch.zeros(5, device=dev, dtype=torch.float64); H = torch.zeros(5, 5, device=dev, dtype=torch.float64)
        for i in range(0, x.shape[0], 2500):
            L = M.token_nll(M.forward(th, x[i:i+2500])[:, M.TS:], y[i:i+2500, M.TS:], b).sum() / ntr
            gi, = torch.autograd.grad(L, th, create_graph=True)
            g += gi.detach().double()
            for k in range(5):
                hk, = torch.autograd.grad(gi[k], th, retain_graph=True)
                H[k] += hk.double()
        g = g.cpu().tolist(); H = H.cpu().tolist()
        res[str(a2)] = dict(grad=g, hess=H, P_a2=-g[2], P_b=-g[3], P_c=-g[4],
                            kappa_b=-H[0][3], kappa_c=-H[0][4], lam_b=-H[1][3], lam_c=-H[1][4])
        r = res[str(a2)]
        print(f'alpha={alpha} a2={a2:5}  grad={[f"{v:.3e}" for v in g]}  kb={r["kappa_b"]:.4e} kc={r["kappa_c"]:.3e} '
              f'lb={r["lam_b"]:.3e} lc={r["lam_c"]:.3e}', flush=True)
    out[str(alpha)] = res
json.dump(out, open(os.path.join(HERE, 'constants.json'), 'w'), indent=1)
