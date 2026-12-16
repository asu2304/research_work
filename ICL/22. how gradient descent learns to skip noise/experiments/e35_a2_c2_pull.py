"""
E35 -- exact per-sequence pulls  P_a = -dL/da2,  P_b = -dL/db2,  P_c = -dL/dc2  at theta = 0.

Covariance law (README_b2_pull Sec 5): vote_i(kappa) = w_i * Cov_{j<i, uniform}(1[x_j = y], phi_ij),
w_i = 1/(f_i[y] + b[y]), y = x_{i+1}.
    a2:  phi_ij = nu_j                    -> vote = w f_i[y] (nu(y) - n_i),   n_i = noise share of keys
    b2:  phi_ij = sigma_i h_j[x_i]        -> vote = sigma_i w X_i(x_i, y)
    c2:  phi_ij = <h_i, h_j>_S            -> vote = w sum_{s in S} h_i[s] X_i(s, y)   (every query)
X_i(s,y) = (1/i) sum_j 1[x_j=y] h_j[s] - f_i[y] (1/i) sum_j h_j[s].
Checked against autograd of src/five.py.
"""
import os, sys, math, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from e34_formula_vs_simulation import generate, bias, TABLES

def pulls_per_sequence(x, alpha, TS=None, dev='cpu'):
    N, T1 = x.shape; T = T1 - 1
    TS = T // 2 if TS is None else TS
    xt = torch.as_tensor(x, device=dev)
    b = torch.as_tensor(bias(alpha), device=dev, dtype=torch.float64)
    cnt = torch.zeros(N, 8, dtype=torch.float64, device=dev)
    Mm = torch.zeros(N, 8, 8, dtype=torch.float64, device=dev)
    Bv = torch.zeros(N, 8, dtype=torch.float64, device=dev)
    tot = torch.zeros(N, 3, dtype=torch.float64, device=dev)
    ar = torch.arange(N, device=dev)
    for t in range(T):
        if t >= TS:
            v, y = xt[:, t], xt[:, t + 1]
            f = cnt[ar, y] / t
            w = 1.0 / (f + b[y])
            n = cnt[:, 4:].sum(1) / t
            tot[:, 0] += w * f * ((y >= 4).double() - n)
            X = (Mm[ar, y, :4] - f[:, None] * Bv[:, :4]) / t          # (N,4) X_i(s,y)
            vc = v.clamp(max=3)
            tot[:, 1] += torch.where(v < 4, w * X[ar, vc], torch.zeros_like(f))
            hq = cnt[:, :4] / t
            tot[:, 2] += w * (hq * X).sum(1)
        h = torch.nn.functional.one_hot(xt[:, 0], 8).double() if t == 0 else cnt / t
        Mm[ar, xt[:, t]] += h
        Bv += h
        cnt[ar, xt[:, t]] += 1
    return (tot / (T - TS)).cpu().numpy()

def check_autograd(alpha=0.7, N=2000, seed=0):
    import five as M
    x = generate(N, 100, alpha, np.random.default_rng(seed))
    ours = pulls_per_sequence(x, alpha).mean(0)
    th = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    xt = torch.as_tensor(x)
    L = M.ce(th, xt[:, :100], xt[:, 1:], alpha); L.backward()
    return ours, -th.grad.numpy()[[2, 3, 4]]

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'check':
        print(check_autograd())
    elif mode == 'quick':
        torch.set_num_threads(8)
        for alpha in (0.2, 0.6, 1.0):
            for T in (100, 1000, 10000):
                N = {100: 20000, 1000: 4000, 10000: 400}[T]
                p = pulls_per_sequence(generate(N, T, alpha, np.random.default_rng(1)), alpha)
                m, se = p.mean(0), p.std(0) / math.sqrt(N)
                print(alpha, T, ' '.join(f'{a:+.4e}({s:.1e})' for a, s in zip(m, se)), flush=True)
    elif mode == 'sim':                       # sim alpha T N seed  -> runs/e35_pulls_sim/sim_a{alpha}_T{T}_s{seed}.json
        alpha, T, N, seed = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        torch.set_num_threads(int(os.environ.get('NT', '2')))
        OUT = os.path.join(HERE, '..', 'runs', 'e35_pulls_sim'); os.makedirs(OUT, exist_ok=True)
        rng = np.random.default_rng(10_000 + seed); vals = []; t0 = time.time()
        while len(vals) < N:
            n = min(2000, N - len(vals))
            vals += pulls_per_sequence(generate(n, T, alpha, rng), alpha).tolist()
        v = np.array(vals)
        r = dict(alpha=alpha, T=T, seed=seed, N=len(v), mean=v.mean(0).tolist(),
                 se=(v.std(0, ddof=1) / math.sqrt(len(v))).tolist(), sd=v.std(0, ddof=1).tolist(),
                 cols=['P_a', 'P_b', 'P_c'], seconds=time.time() - t0)
        json.dump(r, open(os.path.join(OUT, f'sim_a{alpha}_T{T}_s{seed}.json'), 'w'), indent=1)
        print(r, flush=True)
