"""
E36 limA -- small independent simulation check of the T-dependence at points outside the shared T-sweep
(the shared sweep only has alpha 0.6 / 0.8). Exact per-sequence gradient by autograd of src/five.py's forward,
loss on [T/2, T), tables uniform (e34 generator). Verification only (Monte Carlo), CPU, 1 thread.
usage: python e36_limA_simcheck.py <point-id> <T1,T2,...> <N per T>   -> runs/e36_field/limA/simcheck_<id>.json
"""
import json, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import five
from e34_formula_vs_simulation import generate

torch.set_num_threads(1)
E36 = os.path.join(HERE, '..', 'runs', 'e36_field')


def grad_T(theta, alpha, T, N, seed, B=32):
    rng = np.random.default_rng(seed)
    b = five.readout_bias(alpha).double()
    gs, ls = [], []
    for i in range(0, N, B):
        x = torch.as_tensor(generate(min(B, N - i), T, alpha, rng))
        th = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
        f = five.forward(th, x[:, :T]).double()
        y = x[:, 1:T + 1]
        q = f + b
        q = q / q.sum(-1, keepdim=True)
        nll = -torch.log(q.gather(-1, y.unsqueeze(-1)).squeeze(-1).clamp_min(1e-30))[:, T // 2:]
        per = nll.mean(1)
        g, = torch.autograd.grad(per.mean(), th)          # one backward per batch; s.e. from batch spread
        gs.append(g.numpy()); ls.append(per.mean().item())
    gs = np.array(gs)
    return gs.mean(0), gs.std(0, ddof=1) / np.sqrt(len(gs)), float(np.mean(ls))


def main():
    pid, Ts, N = sys.argv[1], [int(t) for t in sys.argv[2].split(',')], int(sys.argv[3])
    tp = json.load(open(os.path.join(E36, 'sim', 'test_points.json')))
    q = next(p for p in tp['traj'] + tp['random'] if p['id'] == pid)
    out = dict(id=pid, theta=q['theta'], alpha=q['alpha'], rows=[])
    for T in Ts:
        t0 = time.time()
        m, se, L = grad_T(q['theta'], q['alpha'], T, N, seed=1000 + T)
        out['rows'].append(dict(T=T, N=N, mean=m.tolist(), se=se.tolist(), loss=L, seconds=time.time() - t0))
        print(pid, T, np.array2string(m, precision=6), 'se', np.array2string(se, precision=1), round(L, 5),
              f'{time.time()-t0:.0f}s', flush=True)
        json.dump(out, open(os.path.join(E36, 'limA', f'simcheck_{pid}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
