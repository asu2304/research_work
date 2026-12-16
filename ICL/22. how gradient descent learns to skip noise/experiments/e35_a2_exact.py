"""
E35-a2 -- EXACT finite-T value of the a2 pull  P_a = -dL/da2  at theta = 0, from (P, alpha) alone.

Per query i (keys x_0..x_{i-1}, target y = x_{i+1}):  vote_i = g_y(f_i[y]) (nu(y) - n_i),  g_y(f) = f/(f+b_y).
Three independence facts (generate() in e34):
  (I1) the signal/noise coin sigma_t ~ Bernoulli(alpha) is i.i.d. at EVERY t (also before the first signal token);
  (I2) noise identities are i.i.d. uniform on N, independent of everything else;
  (I3) the signal tokens, read in order, are a P-chain Y_1, Y_2, ... with Y_1 ~ u = uniform(S).
Hence with M = #signal keys ~ Bin(i, alpha) and C = #keys equal to one fixed noise symbol:
  noise part  (exact) : (1-alpha) E[ g_n(C/i) * M/i ],      (C, i-M-C, M) ~ Multinomial(i; p, 3p, alpha), p=(1-alpha)/4
  signal part (exact) : alpha E[ (1-M/i) sum_y g_s(N_y(M)/i) Q(Y_M, y) ],  Q = (1-alpha) P + alpha P^2
                        (the query token x_i is signal w.p. alpha: one or two chain steps to the target);
                        M = 0 contributes 0 because g_s(0) = 0.
  P_a(T) = mean_{i in [T/2, T)} [noise_i - signal_i].
The chain part is a DP over (Y_m, N_y(m)) for m = 1..T-1; the (i, M) sums are folded into one table-free matrix
W[M, c] = mean_i Bin(M; i, alpha) (1 - M/i) g_s(c/i), so the per-table cost is one O(T^2) DP.
Tables are grouped into orbits of the S_4 relabelling of signal tokens (P_a is invariant).

Also: P_a(inf) and the 1/i coefficient kappa (closed forms, see REPORT.md), and simulation via e35_a2_c2_pull.
Run from F22/experiments:  python e35_a2_exact.py {exact|sim|cert|kappa|selftest} ...
"""
import os, sys, math, json, time, itertools
os.environ.setdefault('TMPDIR', os.path.expanduser('~/.cache/ashu_tmp'))
import numpy as np, torch
from scipy.stats import binom
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from e34_formula_vs_simulation import generate, bias, TABLES, B_SIG, recurrent_classes
OUT = os.path.join(HERE, '..', 'runs', 'e35_theory', 'a2')
torch.set_num_threads(int(os.environ.get('NTH', '4')))
DT = torch.float64


# ------------------------------------------------------------------ tables, orbits
def Pmat(succ):
    P = np.zeros((4, 4))
    for s in range(4):
        for v in succ[s]:
            P[s, v] += 0.5
    return P

def orbits():
    """representatives (index into TABLES) and orbit sizes under relabelling of the 4 signal tokens"""
    key = {}
    for idx, tab in enumerate(TABLES):
        P = Pmat(tab)
        best = None
        for perm in itertools.permutations(range(4)):
            pm = list(perm)
            Q = np.zeros((4, 4)); Q[np.ix_(pm, pm)] = P       # Q[perm s, perm v] = P[s, v]
            k = tuple((2 * Q).astype(int).ravel())
            best = k if best is None or k < best else best
        key.setdefault(best, []).append(idx)
    reps = [v[0] for v in key.values()]; sizes = [len(v) for v in key.values()]
    return np.array(reps), np.array(sizes), list(key.values())


# ------------------------------------------------------------------ closed forms
def g(x, b):
    return x / (x + b)

def class_decomp(P):
    """for each closed class c: absorption prob a_c from u, Doob h-transform (P^h, u^h) on {h>0}, pi on 4 states"""
    succ = [tuple(np.nonzero(P[s])[0]) for s in range(4)]
    cls = recurrent_classes(succ)
    Pn = np.linalg.matrix_power(P, 256)
    out = []
    u = np.full(4, 0.25)
    for c in cls:
        c = list(c)
        h = Pn[:, c].sum(1)                                   # absorption probability into c from each state
        a = float(u @ h)
        sup = h > 1e-12
        Ph = np.zeros((4, 4)); uh = np.zeros(4)
        Ph[np.ix_(sup, sup)] = P[np.ix_(sup, sup)] * h[sup][None, :] / h[sup][:, None]
        uh[sup] = u[sup] * h[sup] / a
        k = len(c); Pc = P[np.ix_(c, c)]
        A = np.vstack([Pc.T - np.eye(k), np.ones((1, k))])
        pic = np.linalg.lstsq(A, np.r_[np.zeros(k), 1.0], rcond=None)[0]
        pi = np.zeros(4); pi[c] = pic
        out.append(dict(cls=c, a=a, Ph=Ph, uh=uh, pi=pi, sup=sup))
    return out

def p_inf(P, alpha, bs=B_SIG):
    """P_a(T -> inf) = alpha(1-alpha) [ G_n - sum_c a_c sum_y pi^c_y g_s(alpha pi^c_y) ]"""
    Gn = alpha / (alpha + 1 + 4 * bs)
    Gs = sum(d['a'] * float((d['pi'] * g(alpha * d['pi'], bs)).sum()) for d in class_decomp(P))
    return alpha * (1 - alpha) * (Gn - Gs), Gn, Gs

def kappa(P, alpha, bs=B_SIG, parts=False):
    """coefficient of 1/i in the per-query pull: P_a(query i) = P_a(inf) + kappa/i + o(1/i)"""
    bn = bias(alpha)[4]; p = (1 - alpha) / 4
    g1 = lambda x, b: b / (x + b) ** 2
    g2 = lambda x, b: -2 * b / (x + b) ** 3
    k_noise = (1 - alpha) * alpha * p * (0.5 * g2(p, bn) * (1 - p) - g1(p, bn))
    k_sig = {'burn': 0.0, 'corr': 0.0, 'var': 0.0, 'cross': 0.0}
    for d in class_decomp(P):
        sup = d['sup']; n = int(sup.sum())
        Ph = d['Ph'][np.ix_(sup, sup)]; pi = d['pi'][sup]; uh = d['uh'][sup]
        Z = np.linalg.inv(np.eye(n) - Ph + np.outer(np.ones(n), pi)); D = Z - np.eye(n)
        B = uh @ Z - pi                                       # burn-in excess count of y
        a0 = alpha * pi
        G1, G2 = g1(a0, bs), g2(a0, bs)
        sig2 = a0 * (1 - a0) + 2 * a0 * np.diag(D)
        w = d['a'] * alpha * pi
        k_sig['burn'] += float((w * (1 - alpha) * G1 * B).sum())
        k_sig['corr'] += float((w * (1 - alpha) * G1 * (np.diag(D) + alpha * (pi - np.diag(Ph)))).sum())
        k_sig['var'] += float((w * 0.5 * (1 - alpha) * G2 * sig2).sum())
        k_sig['cross'] += float((w * (-alpha * (1 - alpha) * pi * G1)).sum())
    k = k_noise - sum(k_sig.values())
    return (k, k_noise, k_sig) if parts else k


# ------------------------------------------------------------------ exact finite T
def window(T, TS=None):
    TS = T // 2 if TS is None else TS
    return np.arange(TS, T)

def noise_part(alpha, T, TS=None):
    """mean over window of (1-alpha) E[g_n(C/i) M/i]  (exact multinomial)"""
    bn = bias(alpha)[4]; p = (1 - alpha) / 4; vals = []
    for i in window(T, TS):
        C = np.arange(i + 1)
        pc = binom.pmf(C, i, p)
        EM = (i - C) * alpha / (1 - p)                         # E[M | C]
        vals.append((1 - alpha) * (pc * g(C / i, bn) * EM / i).sum())
    return float(np.mean(vals)), np.array(vals)

def W_matrix(alpha, T, TS=None):
    """W[M, c] = mean_i Bin(M; i, alpha)(1 - M/i) g_s(c/i) for M, c in 0..T-1"""
    I = window(T, TS); Ms = np.arange(T)
    Bm = binom.pmf(Ms[None, :], I[:, None], alpha) * np.clip(1 - Ms[None, :] / I[:, None], 0, None)
    Gm = g(Ms[None, :] / I[:, None], B_SIG)
    return torch.as_tensor(Bm.T @ Gm / len(I), dtype=DT)       # (M, c)

def signal_part(Ps, alpha, T, TS=None, W=None, per_query=False):
    """alpha E[(1-M/i) sum_y g_s(N_y(M)/i) Q(Y_M,y)] averaged over the window, for a batch of tables Ps (G,4,4)"""
    W = W_matrix(alpha, T, TS) if W is None else W
    Ps = torch.as_tensor(np.asarray(Ps), dtype=DT); G = Ps.shape[0]
    Q = (1 - alpha) * Ps + alpha * Ps @ Ps                     # (G, s, y)
    C = T + 1
    p = torch.zeros(G, 4, 4, C, dtype=DT)                      # (table, y, s, count of y)
    for y in range(4):
        for s in range(4):
            p[:, y, s, int(s == y)] = 0.25
    Qys = Q.permute(0, 2, 1).unsqueeze(-1).contiguous()        # (G, y, s, 1) = Q[s, y]
    Pt = Ps.transpose(1, 2).unsqueeze(1).contiguous()          # (G, 1, t, s) = P[s, t]
    ar4 = torch.arange(4)
    tot = torch.zeros(G, dtype=DT)
    for m in range(1, T):
        cm = min(m + 1, C)                                     # counts 0..m possible
        pc = p[..., :cm]
        r = (pc * Qys).sum((1, 2))                             # (G, c): sum_{y,s} p_m(s,c) Q(s,y)
        tot += alpha * (r @ W[m, :cm])
        if m == T - 1:
            break
        pn = torch.matmul(Pt, pc)                              # (G, y, t, c): one chain step
        nxt = torch.zeros(G, 4, 4, cm + 1, dtype=DT)
        nxt[..., :cm] = pn
        nxt[:, ar4, ar4, :] = 0                                # landing on t == y increments its count
        nxt[:, ar4, ar4, 1:] = pn[:, ar4, ar4, :]
        p[..., :cm + 1] = nxt
    return tot.numpy()

def exact_Pa(alpha, T, reps=None, TS=None):
    reps_idx, sizes, _ = orbits() if reps is None else reps
    Ps = np.stack([Pmat(TABLES[r]) for r in reps_idx])
    nz, _ = noise_part(alpha, T, TS)
    sg = signal_part(Ps, alpha, T, TS)
    per = nz - sg
    return float((per * sizes).sum() / sizes.sum()), per, nz, sg


# ------------------------------------------------------------------ simulation (stratified over tables)
def simulate(alpha, T, k, seed=0, chunk=1296):
    from e35_a2_c2_pull import pulls_per_sequence
    rng = np.random.default_rng(seed)
    vals = np.zeros((k, 1296))
    for r in range(k):
        x = generate(1296, T, alpha, rng, tables=TABLES)
        vals[r] = pulls_per_sequence(x, alpha)[:, 0]
    m = vals.mean(0)                                           # per-table mean
    est = m.mean()
    se = math.sqrt((vals.var(0, ddof=1) / k).sum()) / 1296
    return est, se


if __name__ == '__main__':
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if mode == 'selftest':
        # brute force: exact signal/noise parts for one table at small T by enumerating all sequences? too big;
        # instead compare the DP with a direct Monte-Carlo of the SAME conditional formula at T=20.
        reps, sizes, groups = orbits()
        print('orbits', len(reps), 'sizes sum', sizes.sum())
        alpha, T = 0.6, 20
        print('exact', exact_Pa(alpha, T)[0])
    elif mode == 'exact':
        alphas = [float(a) for a in sys.argv[2].split(',')]
        Ts = [int(t) for t in sys.argv[3].split(',')]
        reps, sizes, groups = orbits()
        res = []
        for T in Ts:
            for a in alphas:
                t0 = time.time()
                avg, per, nz, sg = exact_Pa(a, T, (reps, sizes, groups))
                Ps = [Pmat(TABLES[r]) for r in reps]
                pinf = float((np.array([p_inf(P, a)[0] for P in Ps]) * sizes).sum() / sizes.sum())
                kap = float((np.array([kappa(P, a) for P in Ps]) * sizes).sum() / sizes.sum())
                hw = float(np.mean(1.0 / window(T)))
                rec = dict(alpha=a, T=T, exact=avg, noise=nz, pinf=pinf, kappa=kap,
                           asym1=pinf + kap * hw, T_times_gap=T * (avg - pinf),
                           max_table=float(per.max()), argmax=int(reps[int(per.argmax())]), secs=time.time() - t0)
                res.append(rec); print(json.dumps(rec), flush=True)
        tag = sys.argv[4] if len(sys.argv) > 4 else 'exact'
        json.dump(res, open(os.path.join(OUT, f'{tag}.json'), 'w'), indent=1)
    elif mode == 'cert':
        # max over the 66 orbits of P_a(T) / (alpha^2 (1-alpha)) on an alpha grid, for each T
        Ts = [int(t) for t in sys.argv[2].split(',')]
        a0, a1, da = [float(v) for v in sys.argv[3].split(',')]
        alphas = list(np.round(np.arange(a0, a1 + 1e-12, da), 6)) + [1e-4, 1 - 1e-4]
        reps, sizes, groups = orbits(); res = []
        Ps = np.stack([Pmat(TABLES[r]) for r in reps])
        for T in Ts:
            t0 = time.time(); worst = (-np.inf, None, None); worst_avg = (-np.inf, None)
            for a in alphas:
                per = noise_part(a, T)[0] - signal_part(Ps, a, T)
                r = per / (a * a * (1 - a)); ravg = float((r * sizes).sum() / sizes.sum())
                if r.max() > worst[0]:
                    worst = (float(r.max()), float(a), int(reps[int(r.argmax())]))
                if ravg > worst_avg[0]:
                    worst_avg = (ravg, float(a))
            rec = dict(T=T, max_ratio=worst[0], at_alpha=worst[1], table=worst[2], max_avg_ratio=worst_avg[0],
                       avg_at_alpha=worst_avg[1], n_alpha=len(alphas), secs=time.time() - t0)
            res.append(rec); print(json.dumps(rec), flush=True)
        json.dump(res, open(os.path.join(OUT, sys.argv[4] if len(sys.argv) > 4 else 'cert.json'), 'w'), indent=1)
    elif mode == 'crit':
        # per orbit: the set of alpha (log grid) where P_a(T) >= 0; reports alpha*(T) = its sup and alpha* T
        Ts = [int(t) for t in sys.argv[2].split(',')]
        lo, hi, n = float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
        alphas = np.geomspace(lo, hi, n)
        reps, sizes, groups = orbits(); res = []
        Ps = np.stack([Pmat(TABLES[r]) for r in reps]); trP = np.trace(Ps, axis1=1, axis2=2)
        for T in Ts:
            t0 = time.time(); R = np.zeros((n, len(reps)))
            for k, a in enumerate(alphas):
                R[k] = (noise_part(a, T)[0] - signal_part(Ps, a, T)) / (a * a * (1 - a))
            pos = R >= 0
            astar = np.array([alphas[pos[:, j]].max() if pos[:, j].any() else 0.0 for j in range(len(reps))])
            gaps = [int(np.any(pos[:, j]) and not pos[:pos[:, j].nonzero()[0].max() + 1, j].all()) for j in range(len(reps))]
            avg = (R * sizes).sum(1) / sizes.sum()
            rec = dict(T=T, n_tables_ever_positive=int(sizes[astar > 0].sum()),
                       tables_by_trace={str(t): int(sizes[(trP == t) & (astar > 0)].sum()) for t in np.unique(trP)},
                       alpha_star_max=float(astar.max()), alphaT_star_max=float(astar.max() * T),
                       worst=int(reps[int(astar.argmax())]), nonconvex_sets=int(sum(gaps)),
                       avg_alpha_star=float(alphas[avg >= 0].max()) if (avg >= 0).any() else 0.0,
                       ratio_at_lo=float(R[0].max()), secs=time.time() - t0)
            res.append(rec); print(json.dumps(rec), flush=True)
        json.dump(res, open(os.path.join(OUT, sys.argv[6] if len(sys.argv) > 6 else 'crit.json'), 'w'), indent=1)
    elif mode == 'sim':
        alphas = [float(a) for a in sys.argv[2].split(',')]
        Ts = [int(t) for t in sys.argv[3].split(',')]
        k = int(sys.argv[4]); res = []
        for T in Ts:
            for a in alphas:
                t0 = time.time()
                est, se = simulate(a, T, k, seed=int(1000 * a) + T)
                rec = dict(alpha=a, T=T, sim=est, se=se, k=k, secs=time.time() - t0)
                res.append(rec); print(json.dumps(rec), flush=True)
        json.dump(res, open(os.path.join(OUT, sys.argv[5] if len(sys.argv) > 5 else 'sim.json'), 'w'), indent=1)
