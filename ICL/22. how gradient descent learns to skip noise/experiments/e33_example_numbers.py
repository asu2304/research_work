"""
E33 -- exact (no sampling) example numbers for the deck, running table succ = {1,2},{0,3},{2,3},{0,1},
alpha = 0.7, labels v = 3, y = 0 (and y = noise), MODEL convention h_0 = e_{x_0} (position 0 sees itself).

For query positions i:  unconditional E[X_i] (fixed labels), Piece A = (1/i) sum_j Cov(1[x_j=y], h_j[v]),
Piece B := Piece A - E[X_i] (= Cov(f,hbar) - R_M), and, conditional on the group G = {x_i = v, x_{i+1} = y}:
E[X_i|G], E[w_i|G], E[w_i X_i|G]. Also the same with key 0 dropped from the key sums (to compare with the
'key 0 left out' convention of the assembly slides).
"""
import json, os, sys
import numpy as np
from e26_exact_pull_dp import trans_matrix, bias

NONE = 4


def run(succ, alpha, v, y, T=100, queries=(10, 25, 50, 75, 99), drop_key0=False):
    P = trans_matrix(succ)
    bs, bn = bias(alpha)
    by = bs if y < 4 else bn
    EM = {}
    for s in range(5):
        out = [(alpha / 4, u, u) for u in range(4)] if s == NONE else \
              [(alpha * P[s, u], u, u) for u in range(4) if P[s, u] > 0]
        out += [((1 - alpha) / 4, 'n', s), (3 * (1 - alpha) / 4, 'o', s)]
        EM[s] = out
    N = T + 2
    M = np.zeros((5, N, N)); EA = np.zeros_like(M); EB = np.zeros_like(M)
    M[NONE, 0, 0] = 1
    nv = np.arange(N)[:, None] * np.ones((1, N)); ny = np.ones((N, 1)) * np.arange(N)[None, :]
    qs = np.array([alpha * P[s, v] for s in range(4)] + [alpha / 4])
    cy = alpha * P[v, y] if y < 4 else (1 - alpha) / 4
    keyA = np.zeros(T); keyAH = np.zeros(T); keyH = np.zeros(T)      # E[a_j], E[a_j h_j], E[h_j]
    res = {}
    for t in range(T + 1):
        if t in queries:
            i = t
            f = ny / i; w = 1 / (f + by)
            X = (EA - f[None] * EB) / i
            Xu = X.sum()
            g = qs[:, None, None] * cy                                   # P(G | state)
            PG = (g * M).sum()
            pieceA = sum(keyAH[j] - keyA[j] * keyH[j] for j in range(i)) / i
            res[i] = dict(EX=float(Xu), pieceA=float(pieceA), pieceB=float(pieceA - Xu),
                          PG=float(PG), EX_G=float((g * X).sum() / PG),
                          Ew_G=float((g * M * w[None]).sum() / PG), EwX_G=float((g * X * w[None]).sum() / PG))
        if t == T:
            break
        nM = np.zeros_like(M); nA = np.zeros_like(M); nB = np.zeros_like(M)
        for s in range(5):
            if not M[s].any():
                continue
            for p, tok, s2 in EM[s]:
                is_v = tok == v
                is_y = (tok == y) if y < 4 else (tok == 'n')
                if t == 0:
                    hB = M[s] * (0.0 if drop_key0 else (1.0 if is_v else 0.0))
                else:
                    hB = M[s] * (nv / t)
                keyA[t] += p * M[s].sum() * is_y
                keyAH[t] += p * hB.sum() * is_y
                keyH[t] += p * hB.sum()
                dv, dy = int(is_v), int(is_y)
                src = (slice(0, N - dv), slice(0, N - dy)); dst = (slice(dv, N), slice(dy, N))
                nM[s2][dst] += (p * M[s])[src]
                nA[s2][dst] += (p * (EA[s] + (hB if is_y else 0)))[src]
                nB[s2][dst] += (p * (EB[s] + hB))[src]
        M, EA, EB = nM, nA, nB
    return res


if __name__ == '__main__':
    succ = ((1, 2), (0, 3), (2, 3), (0, 1)); a = 0.7
    out = {}
    for name, y, d0 in (('signal_model', 0, False), ('signal_dropkey0', 0, True),
                        ('noise_model', 4, False)):
        out[name] = run(succ, a, 3, y, drop_key0=d0)
        for i, r in out[name].items():
            print(name, i, {k: round(v, 6) for k, v in r.items()})
    json.dump(out, open(os.path.join(os.path.dirname(__file__), '..', 'runs', 'e33_example_numbers.json'), 'w'), indent=1)
