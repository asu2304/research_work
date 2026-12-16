"""
E35 c2_exact -- NO-SIMULATION computation of the c2 pull P_c(T) at theta = 0 from (P, alpha).

vote_i = w_i * sum_{s in S} h_i[s] X_i(s, y),   y = x_{i+1},  w_i = 1/(f_i[y] + b[y])
       = w_i / i^2 * ( A1_i - (k/i) A2_i ),     k = c_i[y]  (count of y among keys x_0..x_{i-1})
with the running (integer-time) statistics over keys j < i  (c_j = counts of x_<j, h_j = c_j/j, h_0 = e_{x_0}):
    c[s]   = # s among x_<i                       (degree 1)
    B[s]   = sum_{j<i} h_j[s]                      (degree 1, weights 1/j)
    M[s]   = sum_{j<i} 1[x_j = y] h_j[s]           (degree 2)
    Q2     = sum_s c[s]^2                          (degree 2)
    A1     = sum_s c[s] M[s]                       (degree 3)
    A2     = sum_s c[s] B[s]                       (degree 2)
Emitting token a at time t >= 1 (c = counts before t) maps the vector (1, c, B, M, Q2, A1, A2) AFFINELY:
    a in S:  A1 += 1[a=y](Q2 + c[a])/t + M[a];  A2 += (Q2 + c[a])/t + B[a];  Q2 += 2c[a] + 1
             M[s] += 1[a=y] c[s]/t;  B[s] += c[s]/t;  c[a] += 1
    a in N:  A1 += 1[a=y] Q2/t;  A2 += Q2/t;  M[s] += 1[a=y] c[s]/t;  B[s] += c[s]/t
So the "moment DP" carrying m[stat, z, k] = E[stat * 1[state = z, count_y = k]] is EXACT (z in {none,0..3}).
At query i:  E[vote_i] = sum_{z,k} w(k,i) P2(z,y) (m[A1] - (k/i) m[A2]) / i^2, with the exact two-step label law
P2(z,y) = alpha(1-alpha) P(z,y) + alpha^2 P^2(z,y) for signal y and (1-alpha)/4 for each noise y.
E[vote_i] does not depend on T, so one DP to T_max gives P_c(T) = (2/T) sum_{i=T/2}^{T-1} E[vote_i] for all T <= T_max.

Decomposition (per query, exact): with hbar_i = E[h_i], fbar = E[f_i[y]], wbar = 1/(fbar + b[y]),
H = sum_s h_i[s] X_i(s,y),  Hbar = sum_s hbar_i[s] X_i(s,y):
    vote = wbar Hbar  +  (w - wbar) Hbar  +  wbar (H - Hbar)  +  (w - wbar)(H - Hbar)
             main          w-fluct            h-fluct              cross
and each of main, h-fluct split into the 'hit x label' part (sum_j 1[x_j=y] h_j / i) and the 'f x mean label'
part (- f * sum_j h_j / i).  Also split by target type (signal y / noise y).
"""
import itertools, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from e34_formula_vs_simulation import generate, bias, TABLES, B_SIG
from e35_a2_c2_pull import pulls_per_sequence

OUT = os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_exact')
torch.set_num_threads(int(os.environ.get('NT', '8')))
DT = torch.float64

# stat indices
ONE, C0, B0, M0, Q2, A1, A2 = 0, 1, 5, 9, 13, 14, 15
NST = 16


def shapes():
    """orbits of the 1296 tables under relabelling of the 4 signal states. Returns (reps (n,4,2), counts (n,), orbit id per table)"""
    canon = {}
    ids = np.empty(len(TABLES), int)
    perms = list(itertools.permutations(range(4)))
    reps, counts = [], []
    for t, tab in enumerate(TABLES):
        keys = []
        for p in perms:
            new = [None] * 4
            for s in range(4):
                new[p[s]] = tuple(sorted((p[tab[s][0]], p[tab[s][1]])))
            keys.append(tuple(new))
        key = min(keys)
        if key not in canon:
            canon[key] = len(reps); reps.append(np.array(key)); counts.append(0)
        ids[t] = canon[key]; counts[canon[key]] += 1
    return np.array(reps), np.array(counts), ids


def Pmat(tab):
    P = np.zeros((4, 4))
    for s in range(4):
        for u in tab[s]:
            P[s, u] += 0.5
    return P


def dp(tables, alpha, Tmax, record_terms=True):
    """exact per-query expected c2 votes. tables (n,4,2). Returns dict of arrays (n, 5, Tmax) indexed [table, ycls, i]
    with ycls 0..3 = signal target y, 4 = ALL FOUR noise targets together (one computed, x4 by symmetry)."""
    n = len(tables)
    Bt = n * 5
    yv = np.tile(np.arange(5), n)                     # y per batch element (4 = noise representative)
    Ps = np.stack([Pmat(t) for t in tables])          # (n,4,4)
    Pext = np.zeros((n, 5, 4)); Pext[:, 0, :] = 0.25; Pext[:, 1:, :] = Ps       # from z (none,0..3) to signal a
    psig = torch.as_tensor(np.repeat(alpha * Pext, 5, axis=0), dtype=DT)     # (Bt,5,4)
    # two-step label law P2(z, y)
    P2 = np.zeros((Bt, 5))
    for b in range(Bt):
        tb, y = divmod(b, 5)
        if y < 4:
            P2[b] = alpha * (1 - alpha) * Pext[tb][:, y] + alpha ** 2 * (Pext[tb] @ Ps[tb])[:, y]
        else:
            P2[b] = (1 - alpha) / 4
    P2 = torch.as_tensor(P2, dtype=DT)
    bb = bias(alpha)
    by = torch.as_tensor(np.where(yv < 4, bb[0], bb[4]), dtype=DT)
    mult = torch.as_tensor(np.where(yv < 4, 1.0, 4.0), dtype=DT)            # noise rep counts for 4 noise targets
    isn = torch.as_tensor((yv == 4).astype(float), dtype=DT)
    K = Tmax + 2
    m = torch.zeros(NST, Bt, 5, K, dtype=DT)
    # ---- t = 0 : from state none
    for a in range(4):
        isy = torch.as_tensor((yv == a).astype(float), dtype=DT)
        p = alpha / 4
        z = a + 1
        for kk, wt in ((0, 1 - isy), (1, isy)):
            m[ONE, :, z, kk] += p * wt
            m[C0 + a, :, z, kk] += p * wt
            m[B0 + a, :, z, kk] += p * wt
            m[Q2, :, z, kk] += p * wt
            m[A2, :, z, kk] += p * wt
        m[M0 + a, :, z, 1] += p * isy
        m[A1, :, z, 1] += p * isy
    pn = (1 - alpha) / 4
    m[ONE, :, 0, 0] += pn * (4 - isn)
    m[ONE, :, 0, 1] += pn * isn
    names = ['total', 'main_hit', 'main_f', 'wfl', 'hfl_hit', 'hfl_f', 'cross', 'mass', 'hbar_check']
    res = {k: np.zeros((n, 5, Tmax)) for k in names}
    kk_all = torch.arange(K, dtype=DT)
    for t in range(1, Tmax):
        L = t + 1                                         # k in [0, t] possible before emitting x_t
        mm = m[..., :L]
        # ---------------- query i = t (stats over keys x_0..x_{t-1})
        i = float(t)
        k = kk_all[:L]
        f = k / i                                         # (L,)
        w = 1.0 / (f[None, :] + by[:, None])              # (Bt, L)
        lab = P2[:, :, None]                              # (Bt,5,1)
        H = (mm[A1] - f * mm[A2]) / i ** 2                # E[H 1[z,k]]  (Bt,5,L)
        tot = (w[:, None, :] * lab * H).sum((1, 2))
        res['total'][:, :, t] = (tot * mult).reshape(n, 5).numpy()
        if record_terms:
            mass = mm[ONE]
            Ec = mm[C0:C0 + 4].sum((2, 3))                # (4,Bt)  E[c]
            hbar = Ec / i                                 # (4,Bt)
            fbar = (mass * f).sum((1, 2)) / mass.sum((1, 2))
            wbar = 1.0 / (fbar + by)                      # (Bt,)
            Hb_hit = (hbar[:, :, None, None] * mm[M0:M0 + 4]).sum(0) / i
            Hb_f = -f * (hbar[:, :, None, None] * mm[B0:B0 + 4]).sum(0) / i
            H_hit = mm[A1] / i ** 2
            H_f = -f * mm[A2] / i ** 2
            dw = w - wbar[:, None]
            main_hit = wbar * (lab * Hb_hit).sum((1, 2))
            main_f = wbar * (lab * Hb_f).sum((1, 2))
            wfl = (dw[:, None, :] * lab * (Hb_hit + Hb_f)).sum((1, 2))
            hfl_hit = wbar * (lab * (H_hit - Hb_hit)).sum((1, 2))
            hfl_f = wbar * (lab * (H_f - Hb_f)).sum((1, 2))
            cross = (dw[:, None, :] * lab * (H_hit + H_f - Hb_hit - Hb_f)).sum((1, 2))
            for nm, v in (('main_hit', main_hit), ('main_f', main_f), ('wfl', wfl), ('hfl_hit', hfl_hit),
                          ('hfl_f', hfl_f), ('cross', cross)):
                res[nm][:, :, t] = (v * mult).reshape(n, 5).numpy()
            res['mass'][:, :, t] = mass.sum((1, 2)).reshape(n, 5).numpy()
        # ---------------- emit x_t
        if t == Tmax - 1:
            break
        new = torch.zeros(NST, Bt, 5, L + 1, dtype=DT)
        c = mm[C0:C0 + 4]
        Q = mm[Q2]
        sumc_over_t = c / i                               # (4,Bt,5,L)
        # noise tokens (state unchanged): common part for all noise tokens
        common = mm.clone()
        common[B0:B0 + 4] += sumc_over_t
        common[A2] += Q / i
        wn = (pn * (4 - isn))[None, :, None, None]
        new[..., :L] += wn * common
        ynoise = common.clone()
        ynoise[M0:M0 + 4] += sumc_over_t
        ynoise[A1] += Q / i
        new[..., 1:] += (pn * isn)[None, :, None, None] * ynoise
        # signal tokens
        for a in range(4):
            Ea = (psig[None, :, :, a, None] * mm).sum(2)  # (NST,Bt,L)  aggregated over source states
            isy = torch.as_tensor((yv == a).astype(float), dtype=DT)[:, None]
            ca = Ea[C0 + a]
            U = Ea.clone()
            cq = Ea[C0:C0 + 4] / i
            U[A1] = Ea[A1] + isy * (Ea[Q2] + ca) / i + Ea[M0 + a]
            U[A2] = Ea[A2] + (Ea[Q2] + ca) / i + Ea[B0 + a]
            U[Q2] = Ea[Q2] + 2 * ca + Ea[ONE]
            U[M0:M0 + 4] = Ea[M0:M0 + 4] + isy * cq
            U[B0:B0 + 4] = Ea[B0:B0 + 4] + cq
            U[C0 + a] = ca + Ea[ONE]
            new[:, :, a + 1, :L] += (1 - isy) * U
            new[:, :, a + 1, 1:] += isy * U
        m[..., :L + 1] = new
    return res


def window_mean(e, T):
    """P_c(T) = mean over queries i in [T/2, T) of per-query expected votes e[..., i]"""
    return e[..., T // 2:T].mean(-1)


# ---------------------------------------------------------------- validation vs simulation
def validate(alpha, T, N, tab_idx, seed=0):
    tab = TABLES[tab_idx]
    rng = np.random.default_rng(seed)
    vals = []
    while len(vals) < N:
        nb = min(50000, N - len(vals))
        x = generate(nb, T, alpha, rng, tables=np.repeat(tab[None], nb, 0))
        vals += pulls_per_sequence(x, alpha)[:, 2].tolist()
    v = np.array(vals)
    r = dp(tab[None], alpha, T, record_terms=False)
    ex = window_mean(r['total'].sum(1), T)[0]
    return ex, v.mean(), v.std(ddof=1) / math.sqrt(N)


def validate_avg(alpha, T, N, seed=0):
    """table-averaged: exact over the 66 shapes vs simulation with uniform tables"""
    reps, counts, _ = shapes()
    r = dp(reps, alpha, T, record_terms=False)
    ex = (window_mean(r['total'].sum(1), T) * counts).sum() / counts.sum()
    rng = np.random.default_rng(seed)
    vals = []
    while len(vals) < N:
        nb = min(50000, N - len(vals))
        vals += pulls_per_sequence(generate(nb, T, alpha, rng), alpha)[:, 2].tolist()
    v = np.array(vals)
    return ex, v.mean(), v.std(ddof=1) / math.sqrt(N)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    mode = sys.argv[1]
    if mode == 'shapes':
        reps, counts, ids = shapes()
        print(len(reps), counts.sum(), counts)
    elif mode == 'val':                       # per-table validation
        alpha, T, N, ti = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        t0 = time.time()
        ex, mu, se = validate(alpha, T, N, ti)
        print(f'table {ti} {TABLES[ti].tolist()} alpha {alpha} T {T}: exact {ex:+.6e}  sim {mu:+.6e} ({se:.1e})  '
              f'z={(mu-ex)/se:+.2f}  [{time.time()-t0:.0f}s]', flush=True)
    elif mode == 'valavg':
        alpha, T, N = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        t0 = time.time()
        ex, mu, se = validate_avg(alpha, T, N)
        print(f'AVG alpha {alpha} T {T}: exact {ex:+.6e}  sim {mu:+.6e} ({se:.1e})  z={(mu-ex)/se:+.2f}  '
              f'[{time.time()-t0:.0f}s]', flush=True)
    elif mode == 'grid':                      # certificate at T = 100 on an alpha grid (exact, all 1296 tables)
        T = int(sys.argv[2])
        reps, counts, ids = shapes()
        out = {}
        for alpha in [round(0.05 * k, 2) for k in range(1, 21)]:
            r = dp(reps, alpha, T, record_terms=False)
            pt = window_mean(r['total'].sum(1), T)
            out[alpha] = dict(avg=float((pt * counts).sum() / counts.sum()), per_shape=pt.tolist(),
                              n_neg_tables=int(counts[pt < 0].sum()))
            print(f'alpha {alpha:.2f} T {T}: avg P_c {out[alpha]["avg"]:+.6e}  negative tables {out[alpha]["n_neg_tables"]}/1296'
                  f'  min {pt.min():+.3e}', flush=True)
        json.dump(dict(T=T, counts=counts.tolist(), shapes=reps.tolist(), res=out),
                  open(os.path.join(OUT, f'grid_T{T}.json'), 'w'))
    elif mode == 'run':                       # all shapes, one alpha, Tmax
        alpha, Tmax = float(sys.argv[2]), int(sys.argv[3])
        reps, counts, ids = shapes()
        t0 = time.time()
        r = dp(reps, alpha, Tmax)
        np.savez_compressed(os.path.join(OUT, f'dp_a{alpha}_T{Tmax}.npz'), reps=reps, counts=counts, ids=ids,
                            **r)
        print(f'alpha {alpha} Tmax {Tmax} done in {time.time()-t0:.0f}s', flush=True)
