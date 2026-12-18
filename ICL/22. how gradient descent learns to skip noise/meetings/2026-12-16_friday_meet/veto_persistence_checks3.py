"""
Standard errors for check [3] of veto_persistence_checks.py (idealised Q side), alpha=0.6/0.8, gamma=0.75:
mean and standard error of the per-query Gamma^Q at test positions (same seeds/settings as [3]), in units of
the per-query derivative (gradient entry x number of scored tokens).
"""
import json, math, os, sys
import numpy as np, torch
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src'))
import five as M
torch.set_num_threads(4); torch.set_default_dtype(torch.float64); dev = torch.device('cpu')
KAPPA = json.load(open(os.path.join(F22, 'runs', 'e9_kappa_theory.json')))['kappa']
def loss2(rs_q, rs_k, x, y, a2, b2, c2, alpha):
    Tn = x.shape[1]; oh = torch.nn.functional.one_hot(x, M.V).double(); noise = (x >= M.VS).double()
    s2 = a2 * noise.unsqueeze(1) + b2 * (oh[..., :M.VS] @ rs_k.transpose(1, 2)) + c2 * (rs_q @ rs_k.transpose(1, 2))
    A2 = torch.softmax(s2 + M.causal_mask(Tn, dev).double(), -1); f = A2 @ oh
    b = M.readout_bias(alpha, dev).double(); q = (f + b) / (f + b).sum(-1, keepdim=True)
    return -torch.log(q.gather(-1, y.unsqueeze(-1)).squeeze(-1))[:, M.TS:].mean()
rng = np.random.default_rng(7)
for a in (0.6, 0.8):
    tr = M.load(a, 'test'); x = tr['x'][:3000].to(dev); y = tr['y'][:3000].to(dev)
    b2 = float(np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta'][1000][3])
    cs = b2 / 2 + 0.5 * math.log((1 - a) / a) + KAPPA
    pr = M.perfect_r(x).double()[..., :M.VS]
    for gamma in (0.5, 0.75):
        test = torch.from_numpy(rng.random(x.shape) < 0.05); test[:, :M.TS] = False
        g0 = torch.where(test, torch.full(x.shape, gamma), torch.ones(x.shape))
        for dc in (-1.0, 0.0, 1.0, 2.0):
            c2 = cs + dc
            gq = g0.clone().requires_grad_(True)
            L = loss2(gq.unsqueeze(-1) * pr, g0.unsqueeze(-1) * pr, x, y, -30.0, b2, c2, a)
            dq, = torch.autograd.grad(L, gq)
            v = (-dq[test] * x.shape[0] * (M.T - M.TS)).numpy()
            print(f"alpha={a} gamma={gamma} c2-c2*0={dc:+.0f} c2*gamma-c2*0={c2*gamma-cs:+.2f}: per-query Gamma^Q mean {v.mean():+.4e} "
                  f"+- {v.std()/math.sqrt(len(v)):.1e} (n={len(v)})  t={v.mean()/(v.std()/math.sqrt(len(v))):+.1f}", flush=True)
