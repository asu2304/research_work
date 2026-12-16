"""
E26 -- EXACT population pull P_b = -dL/db2 at theta = 0, by dynamic programming. No sampling.

Data law = folder-14 generator (data_generation.py): before the first signal token there is no
state (index NONE=4); each step emits w.p. alpha a signal token (uniform over 0..3 if no state
yet, else one of the two successors, 1/2 each) and otherwise a uniform noise token 4..7 (state
unchanged).

Covariance law at theta = 0 (deck slides 11-13):
    vote_i = sigma_i w_i X_i,   X_i = (A - f B) / i,
    A = sum_{j<i} 1[x_j=y] h_j[v],   B = sum_{j<i} h_j[v],   f = n_y(<i) / i,   w = 1/(f + b[y]),
    h_0[v] = 1[x_0=v] (position 0 attends to itself),   h_j[v] = n_v(<j) / j  (j >= 1),
with v = x_i, y = x_{i+1}, queries i in [TS, T).

DP state after emitting x_0..x_{t-1}: (s_{t-1}, n_v, n_y). We carry the probability mass M and
the partial expectations E[A ; state], E[B ; state]. A, B are sums of terms that only need the
current counts, so they propagate linearly. Given the state before position i,
P(x_i = v | s) = alpha P(s, v) and, once x_i = v, P(x_{i+1} = y) = alpha P(v, y) (signal y) or
(1 - alpha)/4 (noise y) -- constants, so each query's contribution is a finite sum.

Validated against autograd of src/five.py by exhaustive enumeration of all sequences at small T
(see check_bruteforce below).
"""
import itertools, json, os, sys, time
import numpy as np

NONE = 4
HERE = os.path.dirname(os.path.abspath(__file__))
PERMS = list(itertools.permutations(range(4)))


def bias(alpha, bsig=0.01):
    bn = 1e-9 if alpha >= 1.0 else (1 - alpha) * (1 + 4 * bsig) / (4 * alpha)
    return bsig, bn


def trans_matrix(succ):
    P = np.zeros((4, 4))
    for s in range(4):
        for u in succ[s]:
            P[s, u] += 0.5
    return P


def pull_pair(succ, alpha, v, y, T=100, TS=50, bsig=0.01, dt=np.float64):
    """sum over queries i in [TS,T) of E[vote_i ; x_i = v, x_{i+1} = y]
    (y in 0..3 a signal label; y = 4 stands for ONE specific noise token)"""
    bs, bn = bias(alpha, bsig)
    by = bs if y < 4 else bn
    P = trans_matrix(succ)
    EM = {}
    for s in range(5):
        out = []
        if s == NONE:
            out += [(alpha / 4, u, u) for u in range(4)]
        else:
            out += [(alpha * P[s, u], u, u) for u in range(4) if P[s, u] > 0]
        out.append(((1 - alpha) / 4, 'n', s))        # the tracked noise token
        out.append((3 * (1 - alpha) / 4, 'o', s))    # the other three noise tokens
        EM[s] = [e for e in out if e[0] > 0]
    N = T + 2
    M = np.zeros((5, N, N), dt); EA = np.zeros_like(M); EB = np.zeros_like(M)
    M[NONE, 0, 0] = 1
    nv = np.arange(N, dtype=dt)[:, None] * np.ones((1, N), dt)
    ny = np.ones((N, 1), dt) * np.arange(N, dtype=dt)[None, :]
    cy = alpha * P[v, y] if y < 4 else (1 - alpha) / 4
    qs = np.array([alpha * P[s, v] for s in range(4)] + [alpha / 4], dt)
    per_q = []
    for t in range(T):
        if t >= TS:                                    # query i = t, before x_t is emitted
            f = ny / t
            w = 1 / (f + by)
            per_q.append((qs[:, None, None] * cy * w[None] * (EA - f[None] * EB) / t).sum())
        nM = np.zeros_like(M); nA = np.zeros_like(M); nB = np.zeros_like(M)
        for s in range(5):
            if not M[s].any():
                continue
            for p, tok, s2 in EM[s]:
                is_v = tok == v
                is_y = (tok == y) if y < 4 else (tok == 'n')
                if t == 0:
                    hB = M[s] * (1.0 if is_v else 0.0)
                else:
                    hB = M[s] * (nv / t)
                dv, dy = int(is_v), int(is_y)
                src = (slice(0, N - dv), slice(0, N - dy))
                dst = (slice(dv, N), slice(dy, N))
                nM[s2][dst] += (p * M[s])[src]
                nA[s2][dst] += (p * (EA[s] + (hB if is_y else 0)))[src]
                nB[s2][dst] += (p * (EB[s] + hB))[src]
        M, EA, EB = nM, nA, nB
    return np.array(per_q)


def pull_table(succ, alpha, T=100, TS=50, bsig=0.01, dt=np.float64, per_query=False):
    """exact P_b for one table = mean over queries i in [TS,T) of E[vote_i]"""
    P = trans_matrix(succ)
    tot = np.zeros(T - TS, dt)
    for v in range(4):
        for y in range(4):
            if P[v, y] > 0:
                tot += pull_pair(succ, alpha, v, y, T, TS, bsig, dt)
        if alpha < 1:
            tot += 4 * pull_pair(succ, alpha, v, 4, T, TS, bsig, dt)
    return tot if per_query else tot.mean()


def shape(succ):
    best = None
    for pm in PERMS:
        t = [None] * 4
        for s in range(4):
            t[pm[s]] = tuple(sorted(pm[u] for u in succ[s]))
        t = tuple(t)
        best = t if best is None or t < best else best
    return best


def all_shapes():
    """the 1296 tables grouped by relabelling; returns [(representative, count)]"""
    pairs = list(itertools.combinations(range(4), 2))
    cnt = {}
    for tab in itertools.product(pairs, repeat=4):
        sh = shape(tab)
        cnt[sh] = cnt.get(sh, 0) + 1
    return sorted(cnt.items())


# ------------------------------------------------------------------ validation by enumeration
def check_bruteforce(succ, alpha, T=5, TS=2):
    """-dL/db2 at theta=0 from src/five.py autograd, summed exactly over ALL token sequences"""
    import torch
    sys.path.insert(0, os.path.join(HERE, '..', 'src'))
    import five as F5
    P = trans_matrix(succ)
    seqs, probs = [], []

    def rec(prefix, s, p):
        if len(prefix) == T + 1:
            seqs.append(prefix); probs.append(p); return
        if s == NONE:
            for u in range(4):
                rec(prefix + [u], u, p * alpha / 4)
        else:
            for u in range(4):
                if P[s, u] > 0:
                    rec(prefix + [u], u, p * alpha * P[s, u])
        if alpha < 1:
            for n in range(4, 8):
                rec(prefix + [n], s, p * (1 - alpha) / 4)
    rec([], NONE, 1.0)
    seq = torch.tensor(seqs, dtype=torch.long)
    pr = torch.tensor(probs, dtype=torch.float64)
    x, y = seq[:, :-1], seq[:, 1:]
    th = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    f = F5.forward(th, x).double()
    b = F5.readout_bias(alpha).double()
    nll = F5.token_nll(f, y, b)[:, TS:T]               # (B, T-TS)
    L = (pr[:, None] * nll).sum() / (T - TS)
    L.backward()
    return -th.grad[3].item(), float(pr.sum())


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if mode == 'check':
        for succ, a in [(((1, 2), (0, 3), (2, 3), (0, 1)), 0.7), (((0, 1), (0, 2), (0, 3), (1, 2)), 0.4),
                        (((0, 1), (0, 1), (2, 3), (2, 3)), 0.6), (((2, 3), (2, 3), (0, 1), (0, 1)), 1.0)]:
            for T, TS in [(4, 1), (5, 2)]:
                bf, mass = check_bruteforce(succ, a, T, TS)
                dp = pull_table(succ, a, T, TS)
                print(f'{succ} a={a} T={T}: brute {bf:+.15e}  dp {dp:+.15e}  diff {abs(bf-dp):.1e}  mass {mass:.15f}')
    elif mode == 'run':
        alphas = [float(a) for a in sys.argv[2].split(',')]
        tag = sys.argv[3] if len(sys.argv) > 3 else 'all'
        out_path = os.path.join(HERE, '..', 'runs', f'e26_exact_pull_{tag}.json')
        res = json.load(open(out_path)) if os.path.exists(out_path) else {}
        shapes = all_shapes()
        for a in alphas:
            t0 = time.time()
            rows = []
            for sh, n in shapes:
                pq = pull_table(sh, a, per_query=True)
                rows.append(dict(shape=sh, n=n, pull=float(pq.mean()),
                                 per_query_min=float(pq.min()), per_query_max=float(pq.max())))
            avg = sum(r['pull'] * r['n'] for r in rows) / 1296
            res[repr(a)] = dict(average=avg, rows=rows)
            json.dump(res, open(out_path, 'w'), indent=1)
            neg = [r for r in rows if r['pull'] <= 0]
            print(f'alpha={a}: average pull {avg:.6e}; min shape {min(r["pull"] for r in rows):.3e}; '
                  f'nonpositive shapes {len(neg)} ({time.time()-t0:.0f}s)', flush=True)
