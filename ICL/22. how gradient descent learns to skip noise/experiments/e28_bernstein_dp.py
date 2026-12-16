"""
E28 -- the exact T=100 pull P_b as an explicit function of alpha (no alpha grid).

Every emitted token contributes a factor alpha (signal) or (1-alpha) (noise) times an alpha-free
number (1/2 successor, 1/4 first token / noise label). So if the recursion of e26 also tracks
k = number of signal tokens so far, every probability is (alpha-free coefficient) * alpha^k (1-alpha)^(t-k).
The only other alpha-dependence is the readout bias of NOISE targets, b_noise = c0 (1-alpha)/alpha,
c0 = (1 + 4 b_sig)/4 = 0.26, inside w = 1/(f + b_noise).

Output, for one table and the window i in [TS, T):
    P_b(alpha) = 1/(T-TS) * sum_i [ sum_k Csig[i,k] alpha^(k+2) (1-alpha)^(i-k)
                                  + sum_{k,n} Cnoi[i,k,n] alpha^(k+1) (1-alpha)^(i+1-k) w_n(alpha) ]
    w_n(alpha) = 1/(n/i + c0 (1-alpha)/alpha)       (signal-target weights are alpha-free, folded into Csig)
plus |.|-sums of the same terms (for a rigorous rounding bound). Validated against e26 at fixed alpha.
"""
import os, sys, time, json
import numpy as np
from e26_exact_pull_dp import trans_matrix, all_shapes, pull_table

NONE = 4
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'runs', 'e28_bernstein')


def coeffs_pair(succ, v, y, T=100, TS=50, bsig=0.01, dt=np.float64):
    """returns (C, Cabs): signal y -> arrays (T-TS, T+3); noise y (y=4) -> (T-TS, T+3, T+2)"""
    P = trans_matrix(succ)
    noise_y = y >= 4
    EM = {}
    for s in range(5):
        out = []   # (coef, kind, dest, dk)
        if s == NONE:
            out += [(0.25, u, u, 1) for u in range(4)]
        else:
            out += [(P[s, u], u, u, 1) for u in range(4) if P[s, u] > 0]
        out.append((0.25, 'n', s, 0))
        out.append((0.75, 'o', s, 0))
        EM[s] = out
    N, K = T + 2, T + 3
    M = np.zeros((5, N, N, K), dt); EA = np.zeros_like(M); EB = np.zeros_like(M)
    M[NONE, 0, 0, 0] = 1
    nvv = np.arange(N, dtype=dt)
    qs = np.array([P[s, v] for s in range(4)] + [0.25], dt)
    if noise_y:
        C = np.zeros((T - TS, K, N), dt); Cabs = np.zeros_like(C)
    else:
        C = np.zeros((T - TS, K), dt); Cabs = np.zeros_like(C)
    for t in range(T):
        h = t + 1                                         # active extent of every axis (counts, k <= t)
        if t >= TS:
            i = t
            ny = np.arange(h, dtype=dt)
            f = ny / i
            X = (EA[:, :h, :h, :h] - f[None, None, :, None] * EB[:, :h, :h, :h]) / i
            Xa = (EA[:, :h, :h, :h] + f[None, None, :, None] * EB[:, :h, :h, :h]) / i
            X = (qs[:, None, None, None] * X).sum(0)          # (nv, ny, k)
            Xa = (qs[:, None, None, None] * Xa).sum(0)
            if noise_y:
                C[i - TS, :h, :h] = 0.25 * X.sum(0).T             # [k, n]
                Cabs[i - TS, :h, :h] = 0.25 * Xa.sum(0).T
            else:
                w = 1.0 / (f + bsig)
                C[i - TS, :h] = P[v, y] * (X * w[None, :, None]).sum((0, 1))
                Cabs[i - TS, :h] = P[v, y] * (Xa * w[None, :, None]).sum((0, 1))
        nM = np.zeros_like(M); nA = np.zeros_like(M); nB = np.zeros_like(M)
        hB_base = None
        for s in range(5):
            Ms = M[s, :h, :h, :h]
            if not Ms.any():
                continue
            for c, tok, s2, dk in EM[s]:
                is_v = tok == v
                is_y = (tok == 'n') if noise_y else (tok == y)
                if t == 0:
                    hB = Ms * (1.0 if is_v else 0.0)
                else:
                    hB = Ms * (nvv[:h] / t)[:, None, None]
                dv, dy = int(is_v), int(is_y)
                dst = (s2, slice(dv, dv + h), slice(dy, dy + h), slice(dk, dk + h))
                nM[dst] += c * Ms
                nA[dst] += c * (EA[s, :h, :h, :h] + (hB if is_y else 0))
                nB[dst] += c * (EB[s, :h, :h, :h] + hB)
        M, EA, EB = nM, nA, nB
    return C, Cabs


def table_coeffs(succ, T=100, TS=50, dt=np.float64):
    P = trans_matrix(succ)
    N, K = T + 2, T + 3
    Cs = np.zeros((T - TS, K), dt); Csa = np.zeros_like(Cs)
    Cn = np.zeros((T - TS, K, N), dt); Cna = np.zeros_like(Cn)
    for v in range(4):
        for y in range(4):
            if P[v, y] > 0:
                c, ca = coeffs_pair(succ, v, y, T, TS, dt=dt); Cs += c; Csa += ca
        c, ca = coeffs_pair(succ, v, 4, T, TS, dt=dt); Cn += 4 * c; Cna += 4 * ca
    return Cs, Csa, Cn, Cna


def evaluate(Cs, Cn, alpha, T=100, TS=50, c0=0.26):
    a = alpha; tot = 0.0
    k = np.arange(Cs.shape[1])
    n = np.arange(Cn.shape[2])
    for r in range(T - TS):
        i = TS + r
        tot += (Cs[r] * a ** (k + 2) * (1 - a) ** np.maximum(i - k, 0) * (k <= i)).sum()
        w = 1.0 / (n / i + c0 * (1 - a) / a)
        base = a ** (k + 1) * (1 - a) ** np.maximum(i + 1 - k, 0) * (k <= i)
        tot += (Cn[r] * base[:, None] * w[None, :]).sum()
    return tot / (T - TS)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'check':
        succ = ((1, 2), (0, 3), (2, 3), (0, 1))
        t0 = time.time()
        Cs, Csa, Cn, Cna = table_coeffs(succ)
        print('time', time.time() - t0)
        for a in (0.05, 0.3, 0.7, 0.95):
            print(a, evaluate(Cs, Cn, a), pull_table(succ, a))
    elif mode == 'shapes':
        os.makedirs(OUT, exist_ok=True)
        idx = [int(x) for x in sys.argv[2].split(',')]
        shapes = all_shapes()
        for j in idx:
            sh, cnt = shapes[j]
            f = os.path.join(OUT, f'shape_{j:02d}.npz')
            if os.path.exists(f):
                continue
            t0 = time.time()
            Cs, Csa, Cn, Cna = table_coeffs(sh)
            np.savez(f, shape=np.array(sh), count=cnt, Cs=Cs, Csa=Csa, Cn=Cn, Cna=Cna)
            print(j, sh, cnt, f'{time.time()-t0:.0f}s', flush=True)
