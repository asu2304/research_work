"""
E29 -- the pull -dL/db2 at theta = 0 on the ACTUAL training sets, computed exactly (float64) as the finite
sum of the covariance-law votes (deck slide 13), with a rounding bound, and cross-checked against autograd
of src/five.py. Also checks the Adam first step: raw grad = pull_logit / sqrt(108) vs eps = 1e-8.
"""
import json, os, sys, math
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import five as F5


def votes(x, y, alpha, TS=50):
    """per-sequence mean vote over queries TS..T-1, float64.  x, y: (B, T) long"""
    B, T = x.shape
    oh = torch.nn.functional.one_hot(x, 8).double()                     # (B,T,8)
    cum = torch.cumsum(oh, 1)                                            # counts up to and incl. t
    h = torch.zeros_like(oh)
    h[:, 0] = oh[:, 0]                                                   # position 0 sees itself
    j = torch.arange(1, T, dtype=torch.float64).view(1, -1, 1)
    h[:, 1:] = cum[:, :-1] / j                                           # histogram of x_<j
    b = F5.readout_bias(alpha).double()
    tot = torch.zeros(B, dtype=torch.float64)
    for i in range(TS, T):
        v, yy = x[:, i], y[:, i]
        sig = (v < 4).double()
        hv = h[:, :i].gather(2, v.view(-1, 1, 1).expand(B, i, 1)).squeeze(2)   # h_j[v], j<i
        hit = (x[:, :i] == yy.view(-1, 1)).double()
        f = hit.mean(1)
        X = (hit * hv).mean(1) - f * hv.mean(1)
        w = 1.0 / (f + b[yy])
        tot += sig * w * X
    return tot / (T - TS)


if __name__ == '__main__':
    res = {}
    for root in ('14. elimination final convergence confusion', '22. how gradient descent learns to skip noise'):
        d = os.path.join('/home/hariguru/ashutosh/ICL', root, 'dataset', 'train')
        for fn in sorted(os.listdir(d)):
            alpha = float(fn[len('data_x_'):-3])
            D = torch.load(os.path.join(d, fn), weights_only=False)
            x, y = D['x'] if isinstance(D, dict) else D[0], D['y'] if isinstance(D, dict) else D[1]
            pv = torch.cat([votes(x[s:s + 2000], y[s:s + 2000], alpha) for s in range(0, len(x), 2000)])
            pull = pv.mean().item()
            se = (pv.std() / math.sqrt(len(pv))).item()
            # autograd cross-check (float32 model code) on the first 2000 sequences
            th = torch.zeros(5, requires_grad=True)
            L = F5.ce(th, x[:2000], y[:2000], alpha)
            L.backward()
            ag = -th.grad[3].item()
            res[repr(alpha)] = dict(n=len(x), pull=pull, se_between_sequences=se,
                                    autograd_first2000=ag, covlaw_first2000=pv[:2000].mean().item(),
                                    raw_grad_vs_eps=pull / math.sqrt(108) / 1e-8)
            print(alpha, res[repr(alpha)], flush=True)
    json.dump(res, open(os.path.join(HERE, '..', 'runs', 'e29_empirical_pull.json'), 'w'), indent=1)
