"""
E35 c2_expand -- simulation of the c2 pull with a Rao-Blackwellised target and the mean-field control variate.

Per sequence, per query i in [T/2, T):
  act   = w_i sum_s h_i[s] X_i(s, y)              exact c2 vote (identical to e35_a2_c2_pull.pulls_per_sequence col 2)
  actRB = sum_y p(y | state_i) w_i(y) sum_s h_i[s] X_i(s, y)     (target averaged out exactly; same expectation)
  cv    = Cov_{j<i}( r(x_j), G_j )                mean-field functional; its expectation M_i is known exactly
Outputs mean/se of T*act, T*actRB, T*cv and T*(actRB - cv).

usage: python3 e35_c2_expand_sim.py ALPHA T N SEED [BATCH]
"""
import os, sys, math, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e34_formula_vs_simulation import generate, bias, TABLES
from e35_c2_expand_theory import table_objects, two_class

OUT = os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_expand')


def per_table_rg(alpha):
    R = np.zeros((len(TABLES), 8)); G = np.zeros((len(TABLES), 8))
    for n, t in enumerate(TABLES):
        if two_class(t):
            continue                       # exact pull 0 (tokens i.i.d. given the class); cv := 0
        o = table_objects(t, alpha)
        R[n], G[n] = o['rt'], o['gt']
    return R, G


def run_batch(alpha, T, N, rng, Rtab, Gtab, TS=None):
    TS = T // 2 if TS is None else TS
    idx = rng.integers(0, len(TABLES), N)
    tabs = TABLES[idx]
    x = generate(N, T, alpha, rng, tables=tabs)
    xt = torch.as_tensor(x)
    b = torch.as_tensor(bias(alpha), dtype=torch.float64)
    # p(y | state): rows 0..3 state, row 4 = no state yet
    Pt = np.zeros((N, 5, 8))
    for k in range(2):
        np.add.at(Pt, (np.arange(N)[:, None], np.arange(4)[None, :], tabs[:, :, k]), 0.5 * alpha)
    Pt[:, 4, :4] = alpha / 4
    Pt[:, :, 4:] = (1 - alpha) / 4
    Pt = torch.as_tensor(Pt)
    rr = torch.as_tensor(Rtab[idx]); gg = torch.as_tensor(Gtab[idx])
    ar = torch.arange(N)
    cnt = torch.zeros(N, 8, dtype=torch.float64)
    Mm = torch.zeros(N, 8, 8, dtype=torch.float64)
    Bv = torch.zeros(N, 8, dtype=torch.float64)
    Sg = torch.zeros(N, dtype=torch.float64); Sr = torch.zeros(N, dtype=torch.float64)
    SrG = torch.zeros(N, dtype=torch.float64); SG = torch.zeros(N, dtype=torch.float64)
    state = torch.full((N,), 4, dtype=torch.long)
    tot = torch.zeros(N, 3, dtype=torch.float64)
    for t in range(T):
        v = xt[:, t]
        if t >= TS:
            y = xt[:, t + 1]
            hq = cnt / t                                           # h_i = f_i (8)
            X = (Mm[:, :, :4] - hq[:, :, None] * Bv[:, None, :4]) / t   # (N, 8 targets, 4 s)
            V = (X * hq[:, None, :4]).sum(2) / (hq + b)            # vote for each possible target
            tot[:, 0] += V[ar, y]
            st = torch.where(v < 4, v, state)                       # state after token i
            tot[:, 1] += (Pt[ar, st] * V).sum(1)
            tot[:, 2] += SrG / t - (Sr / t) * (SG / t)
        h = torch.nn.functional.one_hot(xt[:, 0], 8).double() if t == 0 else cnt / t
        G = gg[ar, xt[:, 0]] if t == 0 else Sg / t
        rv = rr[ar, v]
        SrG += rv * G; SG += G; Sr += rv; Sg += gg[ar, v]
        Mm[ar, v] += h
        Bv += h
        cnt[ar, v] += 1
        state = torch.where(v < 4, v, state)
    return (tot / (T - TS)).numpy()


if __name__ == '__main__':
    alpha, T, N, seed = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    batch = int(sys.argv[5]) if len(sys.argv) > 5 else 20000
    torch.set_num_threads(int(os.environ.get('NT', '8')))
    os.makedirs(OUT, exist_ok=True)
    Rtab, Gtab = per_table_rg(alpha)
    rng = np.random.default_rng(seed)
    t0 = time.time(); vals = []
    while sum(len(v) for v in vals) < N:
        n = min(batch, N - sum(len(v) for v in vals))
        vals.append(run_batch(alpha, T, n, rng, Rtab, Gtab))
        print(f'{sum(len(v) for v in vals)} done, {time.time()-t0:.0f}s', flush=True)
    v = np.concatenate(vals) * T
    cols = dict(act=v[:, 0], actRB=v[:, 1], cv=v[:, 2], diff=v[:, 1] - v[:, 2])
    res = dict(alpha=alpha, T=T, N=len(v), seed=seed, seconds=time.time() - t0,
               **{k: [float(c.mean()), float(c.std(ddof=1) / math.sqrt(len(c)))] for k, c in cols.items()})
    json.dump(res, open(os.path.join(OUT, f'sim_a{alpha}_T{T}_s{seed}.json'), 'w'), indent=1)
    print(json.dumps(res), flush=True)
