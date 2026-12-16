"""
E35 c2_mech -- instrumented per-query c2 vote.

Exact identities used (all checked numerically here):
  vote_i = w_i sum_s h_i[s] X_i(s,y) = U_Y / (f_Y + b_Y),    U_y := sum_{s in S} f_s X_i(s,y)   (h_i = f_i at theta=0)
  sum_y U_y = 0 over all 8 tokens  (every key holds exactly one token)  -> finite-sample form of D 1 = 0
Rao-Blackwell: E[vote_i] = E[ sum_y q_y U_y/(f_y+b_y) ],  q_y = Pr(x_{i+1}=y | x_<=i) (needs the state, i.e. the table).
Outputs per sequence (mean over queries i in [T/2,T)):
  0 exact vote, 1 RB vote, 2 RB vote with b=0 (b->0 in w only), 3 RB signal-target part, 4 RB noise-target part,
  5 sum_y q_y U_y (unweighted), 6..13 E-part: U_y for y=0..7 (mean over queries) -- for E[U_y] structure
"""
import os, sys, math, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import generate, bias, TABLES

NOUT = 14

def mech_per_sequence(x, tables, alpha, TS=None):
    N, T1 = x.shape; T = T1 - 1
    TS = T // 2 if TS is None else TS
    xt = torch.as_tensor(x)
    b = torch.as_tensor(bias(alpha), dtype=torch.float64)
    P = torch.zeros(N, 4, 4, dtype=torch.float64)
    ar = torch.arange(N)
    tb = torch.as_tensor(tables)
    for k in range(2):
        P[ar[:, None], torch.arange(4)[None, :], tb[:, :, k]] += 0.5
    cnt = torch.zeros(N, 8, dtype=torch.float64)
    Mm = torch.zeros(N, 8, 8, dtype=torch.float64)
    Bv = torch.zeros(N, 8, dtype=torch.float64)
    tot = torch.zeros(N, NOUT, dtype=torch.float64)
    state = torch.full((N,), -1, dtype=torch.long)
    for t in range(T):
        tok = xt[:, t]
        state = torch.where(tok < 4, tok, state)               # state after x_t
        if t >= TS:
            y = xt[:, t + 1]
            f = cnt / t
            X = (Mm[:, :, :4] - f[:, :, None] * Bv[:, None, :4]) / t     # (N,8 y,4 s)
            U = (X * f[:, None, :4]).sum(2)                             # (N,8)
            # exact vote
            tot[:, 0] += U[ar, y] / (f[ar, y] + b[y])
            # q_y = Pr(x_{t+1}=y | x_<=t)
            q = torch.empty(N, 8, dtype=torch.float64)
            q[:, 4:] = (1 - alpha) / 4
            ps = torch.where((state >= 0)[:, None], P[ar, state.clamp(min=0)], torch.full((N, 4), 0.25, dtype=torch.float64))
            q[:, :4] = alpha * ps
            wb = q / (f + b)
            tot[:, 1] += (wb * U).sum(1)
            w0 = torch.where(f > 0, q / f.clamp(min=1e-300), torch.zeros_like(f))
            tot[:, 2] += (w0 * U).sum(1)
            tot[:, 3] += (wb[:, :4] * U[:, :4]).sum(1)
            tot[:, 4] += (wb[:, 4:] * U[:, 4:]).sum(1)
            tot[:, 5] += (q * U).sum(1)
            tot[:, 6:14] += U
        h = torch.nn.functional.one_hot(xt[:, 0], 8).double() if t == 0 else cnt / t
        Mm[ar, xt[:, t]] += h
        Bv += h
        cnt[ar, xt[:, t]] += 1
    return (tot / (T - TS)).numpy()

def run(alpha, T, N, seed, batch=4000):
    rng = np.random.default_rng(seed); out = []; tabs = []
    while sum(len(o) for o in out) < N:
        n = min(batch, N - sum(len(o) for o in out))
        ti = rng.integers(0, len(TABLES), n); tables = TABLES[ti]
        x = generate(n, T, alpha, rng, tables=tables)
        out.append(mech_per_sequence(x, tables, alpha)); tabs.append(ti)
    return np.concatenate(out), np.concatenate(tabs)

if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('NT', '8')))
    alpha, T, N, seed = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    t0 = time.time()
    v, ti = run(alpha, T, N, seed)
    OUT = os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_mech', 'sim')
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f'mech_a{alpha}_T{T}_s{seed}.npz'), v=v, ti=ti)
    m, se = v.mean(0), v.std(0) / math.sqrt(len(v))
    names = ['exact', 'RB', 'RB_b0', 'RB_sigY', 'RB_noiseY', 'sum qU'] + [f'U{y}' for y in range(8)]
    print(f'alpha={alpha} T={T} N={N} {time.time()-t0:.0f}s')
    for n_, a, s in zip(names, m, se):
        print(f'  {n_:10s} {a:+.4e} ({s:.1e})   T*={a*T:+.4f}')
