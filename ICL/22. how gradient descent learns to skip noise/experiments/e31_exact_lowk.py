"""
E31 -- EXACT rational Bernstein coefficients of P_b(alpha) for k <= KMAX signal keys (the low orders
in alpha), same recursion as e28 but in fractions.Fraction and with states k > KMAX dropped
(k never decreases). Used to prove that the alpha^3 and alpha^4 Taylor coefficients of the
table-averaged pull are exactly zero and to get the exact alpha^5 contribution of these terms.
"""
import os, sys, pickle, time
from fractions import Fraction as Fr
import numpy as np
from e26_exact_pull_dp import trans_matrix, all_shapes

NONE = 4
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'runs', 'e31_lowk')


def coeffs_pair(succ, v, y, KMAX=2, T=100, TS=50, bsig=Fr(1, 100)):
    P = [[Fr(0)] * 4 for _ in range(4)]
    for s in range(4):
        for u in succ[s]:
            P[s][u] += Fr(1, 2)
    noise_y = y >= 4
    EM = {}
    for s in range(5):
        out = [(Fr(1, 4), u, u, 1) for u in range(4)] if s == NONE else \
              [(P[s][u], u, u, 1) for u in range(4) if P[s][u] > 0]
        out += [(Fr(1, 4), 'n', s, 0), (Fr(3, 4), 'o', s, 0)]
        EM[s] = out
    NV = KMAX + 2                      # n_v <= k <= KMAX  (v is a signal token)
    NY = (T + 2) if noise_y else KMAX + 2
    K = KMAX + 1
    z = lambda: np.full((5, NV, NY, K), Fr(0), dtype=object)
    M, EA, EB = z(), z(), z()
    M[NONE, 0, 0, 0] = Fr(1)
    qs = [P[s][v] for s in range(4)] + [Fr(1, 4)]
    C = {}                              # (i, k) -> value  or (i, k, n) -> value
    for t in range(T):
        if t >= TS:
            i = t
            for s in range(5):
                if qs[s] == 0:
                    continue
                for nv in range(NV):
                    for ny in range(NY):
                        f = Fr(ny, i)
                        for k in range(K):
                            a, b = EA[s, nv, ny, k], EB[s, nv, ny, k]
                            if a == 0 and b == 0:
                                continue
                            X = (a - f * b) / i
                            if noise_y:
                                key = (i, k + 1, ny); val = qs[s] * Fr(1, 4) * X
                            else:
                                key = (i, k + 2); val = qs[s] * P[v][y] * X / (f + bsig)
                            C[key] = C.get(key, Fr(0)) + val
        nM, nA, nB = z(), z(), z()
        for s in range(5):
            for nv in range(NV):
                for ny in range(NY):
                    for k in range(K):
                        m = M[s, nv, ny, k]
                        if m == 0:
                            continue
                        ea, eb = EA[s, nv, ny, k], EB[s, nv, ny, k]
                        for c, tok, s2, dk in EM[s]:
                            k2 = k + dk
                            if k2 > KMAX:
                                continue
                            is_v = tok == v
                            is_y = (tok == 'n') if noise_y else (tok == y)
                            hB = m * (Fr(1) if is_v else Fr(0)) if t == 0 else m * Fr(nv, t)
                            nv2, ny2 = nv + is_v, ny + is_y
                            if ny2 >= NY:
                                continue
                            nM[s2, nv2, ny2, k2] += c * m
                            nA[s2, nv2, ny2, k2] += c * (ea + (hB if is_y else 0))
                            nB[s2, nv2, ny2, k2] += c * (eb + hB)
        M, EA, EB = nM, nA, nB
    return C


def table(succ, KMAX=2):
    P = trans_matrix(succ)
    out = {}
    for v in range(4):
        for y in range(4):
            if P[v, y] > 0:
                for key, val in coeffs_pair(succ, v, y, KMAX).items():
                    out[('s',) + key] = out.get(('s',) + key, Fr(0)) + val
        for key, val in coeffs_pair(succ, v, 4, KMAX).items():
            out[('n',) + key] = out.get(('n',) + key, Fr(0)) + 4 * val
    return out


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    shapes = all_shapes()
    for j in [int(x) for x in sys.argv[1].split(',')]:
        f = os.path.join(OUT, f'shape_{j:02d}.pkl')
        if os.path.exists(f):
            continue
        t0 = time.time()
        res = table(shapes[j][0])
        pickle.dump(dict(shape=shapes[j][0], count=shapes[j][1], C=res), open(f, 'wb'))
        print(j, f'{time.time()-t0:.0f}s', flush=True)
