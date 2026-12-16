"""
E34 -- the b2 pull formula (averaged over all 1296 tables) against simulated gradients on long sequences.

Formula (README_b2_pull.md Section 10, Theorem (ii)):
    P_b(T)  ~  2 ln2 * (ln T / T) * alpha^3 * E_table[S],      S = sum_y C_y / (alpha pi_y + b_sig),
    C_y = sum_v pi_v^2 P(v,y) D(v,y),   D = Z - I,   Z = (I - P + Pi)^{-1}  (on the recurrent class).
Also its sharper form before the integral step:  alpha^3 E[S] * mean_{i in [T/2,T)} H_{i-1}/i.

Simulation: draw a table uniformly per sequence, generate T+1 tokens with the folder-14 law, and compute
the exact per-sequence gradient -dL/db2 at theta = 0 with the covariance law (vote_i = sigma_i w_i X_i,
see e26). One pass over positions with running sums, O(64 T) per sequence, so T = 10^4..10^5 is cheap.
The vote formula is checked against autograd of src/five.py at T = 100 (check_autograd).
"""
import itertools, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
OUT = os.path.join(HERE, '..', 'runs', 'e34_formula_vs_simulation')
B_SIG = 0.01
PAIRS = list(itertools.combinations(range(4), 2))
TABLES = np.array([[list(p) for p in tab] for tab in itertools.product(PAIRS, repeat=4)])   # (1296, 4, 2)


def bias(alpha):
    return np.array([B_SIG] * 4 + [1e-9 if alpha >= 1 else (1 - alpha) * (1 + 4 * B_SIG) / (4 * alpha)] * 4)


# ------------------------------------------------------------------ the formula
def recurrent_classes(succ):
    reach = []
    for s in range(4):
        stack, seen = [s], set()
        while stack:
            u = stack.pop()
            for v in succ[u]:
                if v not in seen:
                    seen.add(v); stack.append(v)
        reach.append(seen)
    cls = []
    for s in range(4):
        if s in reach[s] and all(s in reach[u] for u in reach[s]):
            c = tuple(sorted(reach[s]))
            if c not in cls:
                cls.append(c)
    return cls


def S_table(succ, alpha):
    """S of the table. At most one recurrent class has S != 0 (two classes => both i.i.d. pairs, S = 0),
    and a class that is not reached has... every class is reached with some probability; we weight each
    class by its absorption probability from the uniform first signal token."""
    P4 = np.zeros((4, 4))
    for s in range(4):
        for u in succ[s]:
            P4[s, u] += 0.5
    Pn = np.linalg.matrix_power(P4, 64)
    tot = 0.0
    for c in recurrent_classes(succ):
        absorb = 0.25 * Pn[:, list(c)].sum()                    # P(chain ends in class c)
        k = len(c); P = P4[np.ix_(c, c)]
        A = np.vstack([P.T - np.eye(k), np.ones((1, k))])
        pi = np.linalg.lstsq(A, np.r_[np.zeros(k), 1.0], rcond=None)[0]
        Z = np.linalg.inv(np.eye(k) - P + np.outer(np.ones(k), pi))
        D = Z - np.eye(k)
        C = (pi[:, None] ** 2 * P * D).sum(0)
        tot += absorb * (C / (alpha * pi + B_SIG)).sum()
    return tot


def formula(alpha, T, TS=None):
    TS = T // 2 if TS is None else TS
    ES = np.mean([S_table(t, alpha) for t in TABLES])
    simple = 2 * math.log(2) * math.log(T) / T * alpha ** 3 * ES
    H = np.cumsum(1.0 / np.arange(1, T + 1))                     # H[n-1] = H_n
    sharp = alpha ** 3 * ES * np.mean([H[i - 2] / i for i in range(TS, T)])
    return dict(ES=ES, simple=simple, sharp=sharp)


# ------------------------------------------------------------------ simulation
def generate(N, T, alpha, rng, tables=None):
    """x: (N, T+1) tokens, folder-14 law; tables (N,4,2) drawn uniformly unless given"""
    if tables is None:
        tables = TABLES[rng.integers(0, len(TABLES), N)]
    x = np.empty((N, T + 1), np.int64)
    state = np.full(N, -1)
    ar = np.arange(N)
    for t in range(T + 1):
        sig = rng.random(N) < alpha
        pick = rng.integers(0, 2, N)
        first = rng.integers(0, 4, N)
        nxt = np.where(state < 0, first, tables[ar, np.maximum(state, 0), pick])
        tok = np.where(sig, nxt, 4 + rng.integers(0, 4, N))
        state = np.where(sig, nxt, state)
        x[:, t] = tok
    return x


def pull_per_sequence(x, alpha, TS=None, dev='cpu'):
    """exact -dL/db2 at theta=0 for each sequence (mean over queries i in [TS,T) of vote_i)"""
    N, T1 = x.shape; T = T1 - 1
    TS = T // 2 if TS is None else TS
    xt = torch.as_tensor(x, device=dev)
    b = torch.as_tensor(bias(alpha), device=dev, dtype=torch.float64)
    cnt = torch.zeros(N, 8, dtype=torch.float64, device=dev)
    Mm = torch.zeros(N, 8, 8, dtype=torch.float64, device=dev)    # sum_j e_{x_j} h_j^T
    Bv = torch.zeros(N, 8, dtype=torch.float64, device=dev)       # sum_j h_j
    tot = torch.zeros(N, dtype=torch.float64, device=dev)
    ar = torch.arange(N, device=dev)
    for t in range(T):
        if t >= TS:                                               # query i = t
            v, y = xt[:, t], xt[:, t + 1]
            sig = v < 4
            vc = v.clamp(max=3)
            f = cnt[ar, y] / t
            A = Mm[ar, y, vc]; Bs = Bv[ar, vc]
            X = (A - f * Bs) / t
            tot += torch.where(sig, X / (f + b[y]), torch.zeros_like(X))
        h = torch.nn.functional.one_hot(xt[:, 0], 8).double() if t == 0 else cnt / t
        Mm[ar, xt[:, t]] += h
        Bv += h
        cnt[ar, xt[:, t]] += 1
    return (tot / (T - TS)).cpu().numpy()


def check_autograd(alpha=0.7, N=2000, seed=0):
    """vote formula == -dL/db2 from src/five.py autograd (T = 100)"""
    import five as M
    rng = np.random.default_rng(seed)
    x = generate(N, 100, alpha, rng)
    ours = pull_per_sequence(x, alpha).mean()
    th = torch.zeros(5, dtype=torch.float32, requires_grad=True)
    xt = torch.as_tensor(x)
    L = M.ce(th, xt[:, :100], xt[:, 1:], alpha)
    L.backward()
    return float(ours), float(-th.grad[3])


def simulate(alpha, T, N, batch, seed, dev='cpu'):
    rng = np.random.default_rng(seed)
    vals = []
    t0 = time.time()
    while len(vals) < N:
        n = min(batch, N - len(vals))
        vals += pull_per_sequence(generate(n, T, alpha, rng), alpha, dev=dev).tolist()
    v = np.array(vals)
    return dict(mean=float(v.mean()), se=float(v.std(ddof=1) / math.sqrt(len(v))), N=len(v),
                sd=float(v.std(ddof=1)), seconds=time.time() - t0)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    mode = sys.argv[1]
    if mode == 'check':
        print('vote formula vs autograd (T=100, alpha=0.7):', check_autograd(), flush=True)
    elif mode == 'formula':
        res = {f'{a}': {T: formula(a, T) for T in (100, 1000, 10000, 100000)} for a in (0.4, 0.6, 0.8, 1.0)}
        json.dump(res, open(os.path.join(OUT, 'formula.json'), 'w'), indent=1)
        print(json.dumps(res, indent=1))
    elif mode == 'sim':
        alpha, T, N, seed = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        torch.set_num_threads(int(os.environ.get('NT', '4')))
        r = simulate(alpha, T, N, batch=int(os.environ.get('BATCH', '20000')), seed=seed)
        r.update(alpha=alpha, T=T, seed=seed)
        json.dump(r, open(os.path.join(OUT, f'sim_a{alpha}_T{T}_s{seed}.json'), 'w'), indent=1)
        print(r, flush=True)
