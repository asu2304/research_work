"""
E35 -- THE c2 PULL AT ANY T, EXACTLY, FROM (P, alpha) ALONE.  No sampling, no simulation code imported.

    P_c(T) = (2/T) sum_{i=T/2}^{T-1} sum_y sum_{z,k}  P2(z,y) * w_y(k/i) * ( m_i[A1](z,k) - (k/i) m_i[A2](z,k) ) / i^2

    w_y(f)  = 1/(f + b_y)                                   readout weight of the target
    P2(z,y) = alpha(1-alpha) P(z,y) + alpha^2 P^2(z,y)      signal y   (two steps ahead, x_i marginalised)
            = (1-alpha)/4                                   noise y
    m_t(z,k) = E[ u_t * 1[state = z, count of y among x_<t = k] ]   in R^16
    u_t      = (1, c[0:4], B[0:4], M[0:4], Q2, A1, A2)       running statistics of the keys x_0..x_{t-1}
        c[s] = #s,  B[s] = sum_j h_j[s],  M[s] = sum_j 1[x_j=y] h_j[s],  Q2 = sum c^2,  A1 = c.M,  A2 = c.B
    m_{t+1} = L_t m_t : emitting a token maps u AFFINELY (update table below), so the recursion is exact.

Usage:
    python e35_c2_formula.py check        # reproduce the stored exact T=100 values (66 shapes, 1296 average)
    python e35_c2_formula.py one ALPHA T  # table-averaged P_c(T) by enumerating all 1296 tables
"""
import itertools, json, os, sys
import numpy as np

ONE, C, B, M, Q2, A1, A2 = 0, slice(1, 5), slice(5, 9), slice(9, 13), 13, 14, 15
B_SIG = 0.01


def all_tables():
    """the 1296 tables: each signal state has 2 distinct successors, prob 1/2 each"""
    pairs = list(itertools.combinations(range(4), 2))
    out = []
    for choice in itertools.product(pairs, repeat=4):
        P = np.zeros((4, 4))
        for s, (u, v) in enumerate(choice):
            P[s, u] = P[s, v] = 0.5
        out.append(P)
    return np.array(out)


def c2_votes(P, alpha, T, b_sig=B_SIG):
    """exact E[vote_i] for i = 0..T-1, for a batch of tables P (n,4,4). Returns (n, T)."""
    P = np.asarray(P, float).reshape(-1, 4, 4)
    n = len(P)
    b_noise = (1 - alpha) * (1 + 4 * b_sig) / (4 * alpha)
    Pext = np.concatenate([np.full((n, 1, 4), 0.25), P], 1)        # rows: z = none (uniform first signal), 0..3
    PP = Pext @ P                                                   # two signal steps
    pn = (1 - alpha) / 4
    K = T + 2
    votes = np.zeros((n, T))
    targets = range(4) if alpha >= 1 else range(5)                  # y = 4 stands for the 4 noise tokens (x4)
    for y in targets:
        sig_y = y < 4
        P2 = alpha * (1 - alpha) * Pext[:, :, y] + alpha ** 2 * PP[:, :, y] if sig_y else np.full((n, 5), 4 * pn)
        by = b_sig if sig_y else b_noise
        m = np.zeros((n, 16, 5, K))                                 # m[table, stat, z, k]
        # ---- t = 0
        for a in range(4):
            kk = int(a == y)
            u = np.zeros(16); u[ONE] = 1; u[1 + a] = 1; u[5 + a] = 1; u[Q2] = 1; u[A2] = 1
            u[9 + a] = kk; u[A1] = kk
            m[:, :, a + 1, kk] += alpha / 4 * u
        m[:, ONE, 0, 0] += pn * (4 - (not sig_y))
        m[:, ONE, 0, 1] += pn * (not sig_y)
        for t in range(1, T):
            L = t + 1
            mm = m[..., :L]
            # ---- query i = t
            f = np.arange(L) / t
            H = (mm[:, A1] - f * mm[:, A2]) / t ** 2                # (n,5,L)
            votes[:, t] += np.einsum('nz,k,nzk->n', P2, 1.0 / (f + by), H)
            if t == T - 1:
                break
            # ---- emit x_t
            new = np.zeros((n, 16, 5, L + 1))
            c, Q = mm[:, C], mm[:, Q2]
            com = mm.copy(); com[:, B] += c / t; com[:, A2] += Q / t               # any noise token
            new[..., :L] += pn * (4 - (not sig_y)) * com
            if not sig_y:                                                          # the noise token = y
                hit = com.copy(); hit[:, M] += c / t; hit[:, A1] += Q / t
                new[..., 1:] += pn * hit
            for a in range(4):                                                     # signal token a
                E = np.einsum('nz,nszk->nsk', alpha * Pext[:, :, a], mm)          # sum over source state
                isy = float(a == y)
                ca, cq = E[:, 1 + a], E[:, C] / t
                U = E.copy()
                U[:, A1] = E[:, A1] + isy * (E[:, Q2] + ca) / t + E[:, 9 + a]
                U[:, A2] = E[:, A2] + (E[:, Q2] + ca) / t + E[:, 5 + a]
                U[:, Q2] = E[:, Q2] + 2 * ca + E[:, ONE]
                U[:, M] = E[:, M] + isy * cq
                U[:, B] = E[:, B] + cq
                U[:, 1 + a] = ca + E[:, ONE]
                if isy:
                    new[:, :, a + 1, 1:] += U
                else:
                    new[:, :, a + 1, :L] += U
            m[..., :L + 1] = new
    return votes


def c2_pull(P, alpha, T, b_sig=B_SIG):
    """P_c(T) = window mean of the exact per-query votes; shape (n,)"""
    return c2_votes(P, alpha, T, b_sig)[:, T // 2:T].mean(1)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'check':
        ref = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'runs', 'e35_theory', 'c2_exact',
                                          'grid_T100.json')))
        shapes = np.array(ref['shapes'])
        Ps = np.zeros((len(shapes), 4, 4))
        for i, tab in enumerate(shapes):
            for s in range(4):
                for u in tab[s]:
                    Ps[i, s, u] += 0.5
        tabs = all_tables()
        for alpha in (0.2, 0.6, 1.0):
            r = ref['res'][str(alpha)]
            mine = c2_pull(Ps, alpha, 100)
            avg = c2_pull(tabs, alpha, 100).mean()
            print(f'alpha {alpha}: 66 shapes max|diff| {np.abs(mine - np.array(r["per_shape"])).max():.1e}   '
                  f'1296-table avg {avg:.6e} (stored {r["avg"]:.6e})   negative tables '
                  f'{int((c2_pull(tabs, alpha, 100) < 0).sum())}/1296', flush=True)
    elif mode == 'one':
        alpha, T = float(sys.argv[2]), int(sys.argv[3])
        v = c2_pull(all_tables(), alpha, T)
        print(f'alpha {alpha} T {T}: table-average P_c = {v.mean():.6e}   negative tables {(v < 0).sum()}/1296')
