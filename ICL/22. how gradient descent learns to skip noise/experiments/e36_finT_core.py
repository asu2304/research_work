"""
E36 finT -- the FINITE-T expected gradient G_T(theta; P, alpha) of the five-number model, with NO sampling.

THE DEVICE (Laplace + Feynman-Kac).  For a query i with target y, keys j < i, weights w_j = exp(s_ij):
    l_i = log Z - log(N_y + b_y Z) + log(1 + 1'b),   Z = sum_j w_j,  N_y = sum_j w_j 1[x_j = y]
    dl_i/dth = Z^th/Z - (N_y^th + b_y Z^th)/(N_y + b_y Z),   X^th = sum_j w_j ds_ij/dth (...)
and every term is E[X/Y] or E[log Y] for key-sums X, Y, which we write EXACTLY as
    E[X/Y]   = int_0^inf E[X e^{-lam Y}] dlam,      E[log Y] = int_0^inf (e^{-lam} - E e^{-lam Y}) dlam/lam .
E[e^{-lam Y} ...] is a product of per-key factors along the sequence.  The keys are driven by the Markov chain
    c_j = (s_{j-1}, D_j)      (hidden state before key j, distance from j back to the last signal token)
so the product is a Feynman-Kac forward recursion over c (EXACT: visit counts, run lengths, start-up, transient states,
the noise run right before the query).  What else a key needs -- its layer-1 output r_j and dr_j/dp, dr_j/da1 -- is
    r_j[S] = (e_s + U)/(1 + |U| + e^{a1}(V + Lam(D))),   Lam(D) = sum_{m=1}^{D-1} e^{pm},
where the MARK (U, V) = signal / noise mass of the history BEFORE the last signal (relative to it).  Its law given
(s, t_L) [t_L = position of the last signal] is computed exactly by the forward recursion (iterated function system)
    U' = e^{-pg}(e_{s0} + U),  V' = sum_{d<g} e^{-pd} + e^{-pg} V      (g = gap to the previous signal, s0 its token)
with grid quantisation (cell dU) -- deterministic, error controlled by dU.

APPROXIMATIONS (the only ones):
  A1  marks are drawn independently per key given the chain state (the chain itself is exact);
  A2  the query's own r_i is replaced by the mean of its cluster (K clusters per state; K -> inf removes A2);
  A3  the query's mark is independent of the keys given the chain state;
  quantisation of marks (dU), time classes for t_L, lambda quadrature (trapezoid in log lam, step h).
"""
import math, os, sys, time
import numpy as np
import numba as nb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e35_c2_exact_dp import shapes, Pmat            # noqa: E402

B_SIG = 0.01
NAMES = ('p', 'a1', 'a2', 'b2', 'c2')


def bvec(alpha):
    bn = 1e-9 if alpha >= 1 else (1 - alpha) * (1 + 4 * B_SIG) / (4 * alpha)
    return B_SIG, bn


def succ_of(tab):
    return np.array([sorted(tab[s]) for s in range(4)], dtype=np.int64)


# ------------------------------------------------------------------------------------------------ marks (IFS)
def _merge(s, prob, U, V, dU, dV, cu, cv):
    """merge atoms in the same grid cell (per state s); prob-weighted means of every coordinate"""
    if len(prob) == 0:
        return s, prob, U, V, dU, dV
    key = np.column_stack([s, np.floor(U / cu + 0.5).astype(np.int64),
                           np.floor(np.minimum(V / cv, 4e15) + 0.5).astype(np.int64)])
    # 1-D hash of the 6 integer cell coordinates (deterministic; collisions ~ n^2/2^64)
    hk = np.zeros(len(key), np.uint64)
    for c, mlt in enumerate((0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93,
                             0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53)):
        hk = (hk ^ (key[:, c].astype(np.uint64) + np.uint64(0x9E37 + c))) * np.uint64(mlt)
    _, inv = np.unique(hk, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    pw = np.bincount(inv, prob, n)
    ok = pw > 0
    safe = np.where(ok, pw, 1.0)

    def avg(a):
        if a.ndim == 1:
            return np.bincount(inv, prob * a, n) / safe
        return np.stack([np.bincount(inv, prob * a[:, k], n) for k in range(a.shape[1])], 1) / safe[:, None]
    ss = np.zeros(n, np.int64); ss[inv] = s
    out = (ss, pw, avg(U), avg(V), avg(dU), avg(dV))
    return tuple(o[ok] for o in out)


def mark_law(succ, alpha, p, tmax, cu, cv, pmin=1e-15, amax=3000):
    """M[t] = atoms of the JOINT law of (x_t = s is a signal, mark (U,V,dU/dp,dV/dp)).  M[0]: x_0 uniform, mark 0."""
    eye = np.eye(4)
    gmax = tmax if alpha >= 1 else int(min(tmax, math.ceil(math.log(1e-13) / math.log(max(1 - alpha, 1e-300))) + 1))
    if alpha >= 1:
        gmax = 1
    eg = np.exp(-p * np.arange(gmax + 2))
    cg = np.array([np.exp(-p * np.arange(1, g)).sum() for g in range(gmax + 2)])
    cgp = np.array([(-np.arange(1, g) * np.exp(-p * np.arange(1, g))).sum() for g in range(gmax + 2)])
    z4 = np.zeros((4, 4))
    M = [(np.arange(4), np.full(4, 0.25), z4.copy(), np.zeros(4), z4.copy(), np.zeros(4))]
    for t in range(1, tmax + 1):
        parts = []
        for g in range(1, min(t, gmax) + 1):
            w = alpha * (1 - alpha) ** (g - 1) * 0.5
            if w < 1e-300:
                break
            s0, pr, U0, V0, dU0, dV0 = M[t - g]
            for c in (0, 1):
                s1 = succ[s0, c]
                U = eg[g] * (eye[s0] + U0)
                V = cg[g] + eg[g] * V0
                dU = -g * U + eg[g] * dU0
                dV = cgp[g] - g * eg[g] * V0 + eg[g] * dV0
                parts.append((s1, pr * w, U, V, dU, dV))
        cat = [np.concatenate([q[k] for q in parts]) for k in range(6)]
        keep = cat[1] > pmin
        cat = [c[keep] for c in cat]
        mm = _merge(*cat, cu, cv)
        while len(mm[1]) > amax:          # bounded cost: coarsen the grid (only bites at small p)
            cu *= 1.5; cv *= 1.5
            mm = _merge(*mm, cu, cv)
        M.append(mm)
    return M


# ------------------------------------------------------------------------------------------------ time classes
TC_EDGES = [0, 1, 2, 3, 4, 6, 9, 14, 22, 35, 60]


def tc_of(t):
    k = 0
    for e in TC_EDGES:
        if t >= e:
            k = TC_EDGES.index(e)
    return k


def coarse(prob, U, V, dU, dV, A, cu0, cv0):
    """mean-preserving grid clustering of one (class, state) mark law to <= A atoms"""
    cu, cv = cu0, cv0
    s = np.zeros(len(prob), np.int64)
    while True:
        out = _merge(s, prob, U, V, dU, dV, cu, cv)
        if len(out[1]) <= A:
            return out[1:]
        cu *= 1.4; cv *= 1.4


def class_laws(M, tmax, A, cu, cv):
    """per time class tc and state s: the conditional mark law given (x_{t_L}=s signal), uniform mixture over t_L in
    the class (t_L <= tmax; the last class uses t_L in [60, tmax])."""
    ntc = len(TC_EDGES)
    laws = {}
    for k in range(ntc):
        lo = TC_EDGES[k]; hi = (TC_EDGES[k + 1] - 1) if k + 1 < ntc else tmax
        hi = min(hi, tmax)
        for s in range(4):
            acc = []
            ts = [t for t in range(lo, hi + 1) if t <= tmax]
            for t in ts:
                ss, pr, U, V, dU, dV = M[t]
                m = ss == s
                tot = pr[m].sum()
                if tot <= 0:
                    continue
                acc.append((pr[m] / tot, U[m], V[m], dU[m], dV[m]))
            if not acc:
                laws[k, s] = None
                continue
            n = len(acc)
            cat = [np.concatenate([a[q] for a in acc]) for q in range(5)]
            cat[0] = cat[0] / n
            laws[k, s] = coarse(*cat, A, cu, cv)
    return laws


# ------------------------------------------------------------------------------------------------ r atoms
def lam_D(p, a1, G):
    """log of leak l_D = e^{a1} Lam(D), Lam(D) = sum_{m=1}^{D-1} e^{pm};  rho_D = (d l_D/dp)/l_D.  D = 0..G"""
    logl = np.full(G + 1, -np.inf); rho = np.zeros(G + 1)
    for D in range(2, G + 1):
        m = np.arange(1, D)
        lw = p * m
        mx = lw.max()
        e = np.exp(lw - mx)
        logl[D] = a1 + mx + math.log(e.sum())
        rho[D] = (m * e).sum() / e.sum()
    return logl, rho


def r_atoms(s, U, V, dU, dV, logl, rho, a1):
    """layer-1 output r (4), dr/dp (4), dr/da1 (4) for marks (n,..) at leak (logl, rho). Stable for huge leaks."""
    es = np.zeros(4); es[s] = 1.0
    num = es[None, :] + U                                  # (n,4)
    Q = 1.0 + U.sum(1) + math.exp(a1) * V                   # (n,)
    if logl == -np.inf:
        invD = 1.0 / Q; lfrac = np.zeros_like(Q); lval = 0.0
    else:
        lden = np.logaddexp(np.log(Q), logl)
        invD = np.exp(-lden); lfrac = np.exp(logl - lden)  # l/Den
    r = num * invD[:, None]
    # d Den/dp = sum dU + e^{a1} dV + rho*l
    dDen_p_over = (dU.sum(1) + math.exp(a1) * dV) * invD + rho * lfrac
    dr_p = dU * invD[:, None] - r * dDen_p_over[:, None]
    dDen_a_over = math.exp(a1) * V * invD + lfrac           # (e^{a1}V + l)/Den
    dr_a = -r * dDen_a_over[:, None]
    return r, dr_p, dr_a


# ------------------------------------------------------------------------------------------------ numba kernels
@nb.njit(cache=True)
def _factors(lam, uq, aq, sig, rq, dpq, daq, a2, b2, c2, sref, ybq, bq,
             R, DRP, DRA, PR, succ, val, dual, kap):
    """per-key Laplace factors for ONE group (query vector) and its 4 passes q.
    R/DRP/DRA: (NTC,4,ND,A,4), PR: (NTC,4,ND,A).  ybq[q]: target token for pass q (-1: Y1 pass, 4: noise target).
    val[q,l,tc,s,dc,x], dual[q,l,k,tc,s,dc,x]; x = 0,1 successor c of s, 2 noise."""
    NTC, _, ND, A, _ = R.shape
    L = lam.shape[0]
    for tcs in range(NTC * 4):
        tc = tcs // 4; s = tcs % 4
        if True:
            for dc in range(ND):
                for a in range(A):
                    pr = PR[tc, s, dc, a]
                    if pr == 0.0:
                        continue
                    sc = 0.0; ra = 0.0; dpa = 0.0; daa = 0.0; ov = 0.0; dp1 = 0.0; da1 = 0.0
                    for z in range(4):
                        rz = R[tc, s, dc, a, z]
                        sc += uq[z] * rz
                        ov += rq[z] * rz
                        dp1 += dpq[z] * rz + rq[z] * DRP[tc, s, dc, a, z]
                        da1 += daq[z] * rz + rq[z] * DRA[tc, s, dc, a, z]
                    if sig:
                        ra = R[tc, s, dc, a, aq]; dpa = DRP[tc, s, dc, a, aq]; daa = DRA[tc, s, dc, a, aq]
                    ds = np.empty(5)
                    ds[0] = b2 * dpa + c2 * dp1 - kap[0]
                    ds[1] = b2 * daa + c2 * da1 - kap[1]
                    ds[3] = ra - kap[3]
                    ds[4] = ov - kap[4]
                    for x in range(3):
                        nu = 1.0 if x == 2 else 0.0
                        w = math.exp(a2 * nu + sc - sref)
                        ds[2] = nu - kap[2]
                        tok = succ[s, x] if x < 2 else 4
                        for q in range(4):
                            yb = ybq[q]
                            if yb < 0:                       # Y1 = Z
                                m0 = 1.0; p0 = 1.0; m1 = 0.0; p1 = 0.0
                            else:
                                bb = bq[q]
                                if x < 2:
                                    m0 = (1.0 if tok == yb else 0.0) + bb; p0 = 1.0; m1 = 0.0; p1 = 0.0
                                elif yb == 4:                # noise key, noise target: matches w.p. 1/4
                                    m0 = 1.0 + bb; p0 = 0.25; m1 = bb; p1 = 0.75
                                else:
                                    m0 = bb; p0 = 1.0; m1 = 0.0; p1 = 0.0
                            for l in range(L):
                                e0 = math.exp(-lam[l] * w * m0)
                                v = p0 * e0
                                g = p0 * w * m0 * e0
                                if p1 > 0.0:
                                    e1 = math.exp(-lam[l] * w * m1)
                                    v += p1 * e1
                                    g += p1 * w * m1 * e1
                                val[q, l, tc, s, dc, x] += pr * v
                                for k in range(5):
                                    dual[q, l, k, tc, s, dc, x] += pr * g * ds[k]


@nb.njit(cache=True)
def _fk(lam, hw, hwg, val, dual, val0, dual0, tcmap, dmap, succ, alpha, G, T, ilo, sq, qw, out):
    """Feynman-Kac forward over keys for one group.  F[s,D] = E[e^{-lam Y_<i} 1[c_i=(s,D)]], Gd = its X-dual.
    out[q, i, 0] = -sum_l hw F*qw  (log part), out[q,i,1+k] = sum_l hw*lam*Gd_k*qw, out[q,i,6] = sum qw (P(config))"""
    L = lam.shape[0]
    for ql in range(4 * L):
        q = ql // L; l = ql % L
        if True:
            F = np.zeros((4, G + 1)); Gd = np.zeros((5, 4, G + 1))
            for s in range(4):
                F[s, 1] = 0.25 * val0[q, l, s]
                for k in range(5):
                    Gd[k, s, 1] = 0.25 * dual0[q, l, k, s]
            for i in range(1, T):
                if i >= ilo:
                    s1 = sq
                    for D in range(1, min(i, G) + 1):
                        wq = qw[q, i, D]
                        if wq == 0.0:
                            continue
                        out[l, q, i, 0] -= hw[l] * F[s1, D] * wq
                        for k in range(5):
                            out[l, q, i, 1 + k] += hwg[l] * lam[l] * Gd[k, s1, D] * wq
                if i == T - 1:
                    break
                Fn = np.zeros((4, G + 1)); Gn = np.zeros((5, 4, G + 1))
                for s in range(4):
                    for D in range(1, min(i, G) + 1):
                        f = F[s, D]
                        if f == 0.0:
                            nz = False
                            for k in range(5):
                                if Gd[k, s, D] != 0.0:
                                    nz = True
                            if not nz:
                                continue
                        tc = tcmap[i - D]; dc = dmap[D]
                        for c in range(2):
                            s2 = succ[s, c]
                            v = val[q, l, tc, s, dc, c]
                            pr = 0.5 * alpha
                            Fn[s2, 1] += pr * f * v
                            for k in range(5):
                                Gn[k, s2, 1] += pr * (Gd[k, s, D] * v + f * dual[q, l, k, tc, s, dc, c])
                        if alpha < 1.0:
                            Dn = D + 1 if D < G else G
                            v = val[q, l, tc, s, dc, 2]
                            pr = 1.0 - alpha
                            Fn[s, Dn] += pr * f * v
                            for k in range(5):
                                Gn[k, s, Dn] += pr * (Gd[k, s, D] * v + f * dual[q, l, k, tc, s, dc, 2])
                F = Fn; Gd = Gn


def kappa_of(R, DRP, DRA, PR, uq, aq, sig, rq, dpq, daq, a2, b2, c2, sref, alpha):
    """centring constants: the attention-weighted mean of ds/dtheta over stationary-ish keys (last time class, no leak).
    Subtracting a constant from ds/dtheta for every key leaves dl/dtheta EXACTLY unchanged (both ratios shift by it);
    it only removes the large cancelling parts, so the lambda quadrature works on small numbers."""
    k = R.shape[0] - 1
    r = R[k, :, 0]; dr = DRP[k, :, 0]; da = DRA[k, :, 0]; pr = PR[k, :, 0]       # (4,A,4),(4,A)
    sc = r @ uq
    num = np.zeros(5); den = 0.0
    for x, (px, nu) in enumerate([(alpha, 0.0), (1 - alpha, 1.0)]):
        if px <= 0:
            continue
        w = px * pr * np.exp(a2 * nu + sc - sref)
        ds = np.stack([(b2 * dr[..., aq] if sig else 0 * sc) + c2 * (r @ dpq + dr @ rq),
                       (b2 * da[..., aq] if sig else 0 * sc) + c2 * (r @ daq + da @ rq),
                       np.full_like(sc, nu), (r[..., aq] if sig else 0 * sc), r @ rq], -1)
        num += (w[..., None] * ds).reshape(-1, 5).sum(0); den += w.sum()
    return num / den if den > 0 else np.zeros(5)


# ------------------------------------------------------------------------------------------------ one table
def kmeans_w(X, w, K, iters=30):
    """deterministic weighted k-means (farthest-point init)"""
    n = len(X)
    if n <= K:
        return np.arange(n), X.copy()
    c = [int(np.argmax(w))]
    d = ((X - X[c[0]]) ** 2).sum(1)
    for _ in range(K - 1):
        j = int(np.argmax(d * (w > 0)))
        if d[j] <= 1e-24:
            break
        c.append(j); d = np.minimum(d, ((X - X[j]) ** 2).sum(1))
    C = X[c].copy()
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(2), 1)
        Cn = C.copy()
        for k in range(len(C)):
            m = lab == k
            if w[m].sum() > 0:
                Cn[k] = (w[m, None] * X[m]).sum(0) / w[m].sum()
        if np.allclose(Cn, C):
            break
        C = Cn
    lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(2), 1)
    return lab, C


def table_gT(tab, theta, alpha, T, opts=None, verbose=False):
    """expected per-query gradient g[i] (5) and loss l[i] for i in [T/2, T) for ONE table (no sampling).
    Returns dict(g=(T,5), loss=(T,), ...) with rows i < T/2 zero."""
    o = dict(ilo=None, cu=None, A=24, K=8, h=0.75, tcap=100, Gmax=None, eps_score=0.01, tlo=14.0, thi=6.0, lz=1e-6, lb=1e6, center=True)
    if opts:
        o.update(opts)
    p, a1, a2, b2, c2 = [float(v) for v in theta]
    succ = succ_of(tab)
    bs, bn = bvec(alpha)
    ilo = T // 2 if o['ilo'] is None else o['ilo']
    scale = abs(b2) + abs(c2) + 1e-3
    cu = o['cu'] if o['cu'] else max(1e-4, min(0.05, o['eps_score'] / scale))
    cv = cu / max(math.exp(a1), 1e-12)
    tmax = min(T, o['tcap'])
    # --- chain range G
    if alpha >= 1:
        G = 1
    else:
        Gp = int(math.ceil(math.log(1e-12) / math.log(1 - alpha))) + 1
        G = min(T, Gp if o['Gmax'] is None else min(Gp, o['Gmax']))
    logl, rho = lam_D(p, a1, max(G, 2))
    # D classes: no leak / distinct / r=0
    dmap = np.zeros(G + 1, np.int64); dreps = []   # each class: (logl, rho, zero?)
    dreps.append((-np.inf, 0.0, False))
    for D in range(1, G + 1):
        if logl[D] < math.log(o['lz']):
            dmap[D] = 0
        elif logl[D] > math.log(o['lb']):
            if not any(z for _, _, z in dreps):
                dreps.append((np.inf, 0.0, True))
            dmap[D] = [k for k, d in enumerate(dreps) if d[2]][0]
        else:
            dreps.append((logl[D], rho[D], False)); dmap[D] = len(dreps) - 1
    ND = len(dreps)
    # --- marks
    t0 = time.time()
    M = mark_law(succ, alpha, p, tmax, cu, cv)
    laws = class_laws(M, tmax, o['A'], cu, cv)
    NTC = len(TC_EDGES)
    A = o['A']
    R = np.zeros((NTC, 4, ND, A, 4)); DRP = np.zeros_like(R); DRA = np.zeros_like(R); PR = np.zeros((NTC, 4, ND, A))
    for (k, s), law in laws.items():
        if law is None:
            continue
        pr, U, V, dU, dV = law
        n = len(pr)
        for dc, (lg, rh, zero) in enumerate(dreps):
            if zero:
                PR[k, s, dc, 0] = 1.0           # r = 0 exactly
                continue
            r, dp_, da_ = r_atoms(s, U, V, dU, dV, lg, rh, a1)
            R[k, s, dc, :n] = r; DRP[k, s, dc, :n] = dp_; DRA[k, s, dc, :n] = da_; PR[k, s, dc, :n] = pr
    tcmap = np.array([tc_of(min(t, 10 ** 9)) for t in range(T + 1)], np.int64)
    # --- hidden marginals for P(c_i = (s,D))-independent query cluster weights: computed from atoms directly
    # query clusters per state s': pool atoms over (tc, dc) with weight PR (uniform over classes) -> K clusters
    groups = []   # (s', rep r, rep dr_p, rep dr_a, assignment array (NTC, ND, A))
    for s in range(4):
        m = PR[:, s] > 0
        if not m.any():
            groups.append(None); continue
        X = R[:, s][m]; W = PR[:, s][m]
        lab, C = kmeans_w(X, W, o['K'])
        assign = -np.ones((NTC, ND, A), np.int64); assign[m] = lab
        reps = []
        for k in range(len(C)):
            mk = lab == k
            ww = W[mk] / W[mk].sum()
            reps.append((((ww[:, None]) * X[mk]).sum(0), (ww[:, None] * DRP[:, s][m][mk]).sum(0),
                         (ww[:, None] * DRA[:, s][m][mk]).sum(0)))
        groups.append((reps, assign))
    # --- lambda grid (trapezoid in tau = log lam)
    smax_all = []
    # --- outputs
    g_out = np.zeros((T, 5)); l_out = np.zeros(T)
    Gq = G
    Pconf_tot = np.zeros(T)
    for s1 in range(4):
        if groups[s1] is None:
            continue
        reps, assign = groups[s1]
        for kk, (rq, dpq, daq) in enumerate(reps):
            # P(cluster kk | s1, D, i): sum of atom probs of (tc(i-D), s1, dc(D)) assigned to kk
            pk = np.zeros((NTC, ND))
            for tc in range(NTC):
                for dc in range(ND):
                    pk[tc, dc] = PR[tc, s1, dc][assign[tc, dc] == kk].sum()
            for xc in range(3):
                if xc == 2 and alpha >= 1:
                    continue
                px = alpha / 2 if xc < 2 else 1 - alpha
                sig = xc < 2
                aq = int(succ[s1, xc]) if sig else 0
                si = aq if sig else s1
                uq = c2 * rq.copy()
                if sig:
                    uq[aq] += b2
                # reference score: max over atoms of <u, r> (and 0)
                sc_all = (R * uq).sum(-1)
                sref = max(0.0, float(sc_all[PR > 0].max()))
                # targets: Y1, y=succ0(si), succ1(si), noise
                ybq = np.array([-1, succ[si, 0], succ[si, 1], 4], np.int64)
                bq = np.array([0.0, bs, bs, bn])
                py = np.array([1.0, alpha / 2, alpha / 2, 1 - alpha])
                # lambda range: Y <= T ; lower bound of Y ~ bmin * min weight
                wmin = math.exp(min(a2, 0.0) + float(sc_all[PR > 0].min()) - sref)
                ylb = min(bs, bn if alpha < 1 else bs) * wmin
                tau_lo = -math.log(T) - o['tlo']
                tau_hi = -math.log(ylb) + o['thi']
                nt = int(math.ceil((tau_hi - tau_lo) / o['h'])) + 1
                tau = np.linspace(tau_lo, tau_hi, nt)
                hh = tau[1] - tau[0]
                lam = np.exp(tau)
                hw = np.full(nt, hh); hw[0] = hw[-1] = hh / 2
                hwg = hw.copy(); hwg[0] += 1.0      # + analytic tail int_0^{lam_0} E[X e^{-lam Y}] = lam_0 E[X] (1+O(lam_0 Y))
                val = np.zeros((4, nt, NTC, 4, ND, 3)); dual = np.zeros((4, nt, 5, NTC, 4, ND, 3))
                kap = kappa_of(R, DRP, DRA, PR, uq, aq, sig, rq, dpq, daq, a2, b2, c2, sref, alpha) if o['center'] else np.zeros(5)
                _factors(lam, uq, aq, sig, rq, dpq, daq, a2, b2, c2, sref, ybq, bq, R, DRP, DRA, PR, succ, val, dual, kap)
                # key 0: r_0 = e_{x0}, x0 = s (signal), no derivative of r_0
                val0 = np.zeros((4, nt, 4)); dual0 = np.zeros((4, nt, 5, 4))
                for s in range(4):
                    w0 = math.exp(uq[s] - sref)
                    ds = np.array([c2 * dpq[s], c2 * daq[s], 0.0, 1.0 if (sig and s == aq) else 0.0, rq[s]]) - kap
                    for q in range(4):
                        m0 = 1.0 if ybq[q] < 0 else (1.0 if s == ybq[q] else 0.0) + bq[q]
                        e0 = np.exp(-lam * w0 * m0)
                        val0[q, :, s] = e0
                        dual0[q, :, :, s] = (w0 * m0 * e0)[:, None] * ds[None, :]
                # config weights qw[q, i, D] = P(kk | s1, D, i) * P(x_i | s1) * P(y | s_i)
                qw = np.zeros((4, T, Gq + 1))
                for i in range(ilo, T):
                    for D in range(1, min(i, Gq) + 1):
                        tcq = tcmap[i - D]; dcq = dmap[D]
                        qw[:, i, D] = pk[tcq, dcq] * px * py
                outl = np.zeros((nt, 4, T, 7))
                _fk(lam, hw, hwg, val, dual, val0, dual0, tcmap, dmap, succ, float(alpha), Gq, T, ilo, s1, qw, outl)
                out = outl.sum(0)
                # assemble: E[log Y 1conf] = Pconf * sum hw e^{-lam} + out0 ;  out6 = sum_D qw (not P(c_i)) -> use F at lam->0
                elam = (hw * np.exp(-lam)).sum()
                # P(config) = E[1[c_i] ...] = F at lam = 0: approx by the first lambda (lam tiny) ... recompute exactly:
                # out[q,i,0] = -sum_l hw F_l qw ; F at l=0 ~ P(c) (lam_0 ~ e^{-9}/T)
                # log terms: need P(config) = sum_D P(c_i=(s1,D)) qw  -> take from F at smallest lam (relative err ~ lam*Y)
                # gradient
                g_out += out[0, :, 1:6] - out[1:, :, 1:6].sum(0)
                # loss: log Y1 - sum log Y2  (+ const added later); Pconf part: (P_Y1conf - sum_q P_Y2conf)*elam = 0
                # because sum over y of P(y) = 1 for q=1..3 and Y1 has py=1 : the elam parts cancel exactly.
                l_out += out[0, :, 0] - out[1:, :, 0].sum(0)
    l_out[ilo:] += math.log(1 + 4 * bs + 4 * bn)
    return dict(g=g_out, loss=l_out, G=G, ND=ND, natoms=[len(m[1]) for m in M][-1])


# ------------------------------------------------------------------------------------------------ table average
def _work(args):
    fn, o, theta, alpha, T, opts = args
    reps, _, _ = shapes()
    t0 = time.time()
    r = {'gT': table_gT, 'M1': table_M1}[fn](reps[o], theta, alpha, T, opts)
    r['sec'] = time.time() - t0
    return o, r


def gT(theta, alpha, T, opts=None, orbits=None, verbose=False, fn='gT', nproc=None):
    """per-orbit results (dict orbit -> table_gT output) and orbit sizes; orbits run in nproc processes"""
    reps, counts, _ = shapes()
    idx = list(range(len(reps))) if orbits is None else list(orbits)
    nproc = nproc or int(os.environ.get('FINT_NPROC', '4'))
    jobs = [(fn, o, list(theta), alpha, T, opts) for o in idx]
    res = {}
    if nproc <= 1:
        for j in jobs:
            o, r = _work(j); res[o] = r
    else:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(nproc) as pool:
            for o, r in pool.imap_unordered(_work, jobs):
                res[o] = r
                if verbose:
                    print(f'orbit {o:2d} {r["sec"]:5.1f}s', flush=True)
    return res, counts


# ------------------------------------------------------------------------------------------------ T -> inf (mean field)
def closed_classes(P):
    reach = []
    for s in range(4):
        st, seen = [s], set()
        while st:
            u = st.pop()
            for v in np.nonzero(P[u])[0]:
                if v not in seen:
                    seen.add(v); st.append(v)
        reach.append(seen)
    cls = []
    for s in range(4):
        if s in reach[s] and all(s in reach[u] for u in reach[s]):
            c = tuple(sorted(reach[s]))
            if c not in cls:
                cls.append(c)
    Pn = np.linalg.matrix_power(P, 256)
    out = []
    for c in cls:
        k = len(c); Pc = P[np.ix_(c, c)]
        Am = np.vstack([Pc.T - np.eye(k), np.ones((1, k))])
        pi = np.linalg.lstsq(Am, np.r_[np.zeros(k), 1.0], rcond=None)[0]
        pf = np.zeros(4); pf[list(c)] = pi
        out.append((0.25 * Pn[:, list(c)].sum(), pf))
    return out


def table_ginf(tab, theta, alpha, opts=None, tl=None):
    """G_inf for one table: mean-field limit f -> F(u) = E_key[w e_x]/E_key[w] over the stationary key law of each
    closed class (weighted by absorption probability).  Uses the same mark atoms (law at large t_L) as table_gT."""
    o = dict(A=48, eps_score=0.01, tcap=100, Dmax=None)
    if opts:
        o.update(opts)
    p, a1, a2, b2, c2 = [float(v) for v in theta]
    succ = succ_of(tab); P = Pmat(tab)
    bs, bn = bvec(alpha)
    scale = abs(b2) + abs(c2) + 1e-3
    cu = max(1e-4, min(0.05, o['eps_score'] / scale)); cv = cu / max(math.exp(a1), 1e-12)
    tmax = o['tcap']
    M = mark_law(succ, alpha, p, tmax, cu, cv)
    laws = class_laws(M, tmax, o['A'], cu, cv)
    k_last = len(TC_EDGES) - 1
    Dmax = 1 if alpha >= 1 else int(math.ceil(math.log(1e-13) / math.log(1 - alpha))) + 1
    logl, rho = lam_D(p, a1, max(Dmax, 2))
    pD = np.array([alpha * (1 - alpha) ** (D - 1) for D in range(Dmax + 1)]); pD[0] = 0
    if alpha >= 1:
        pD[1] = 1.0
    # atoms per s: list over D of (prob, r, drp, dra)
    atoms = {}
    for s in range(4):
        law = laws.get((k_last, s))
        if law is None:
            continue
        pr, U, V, dU, dV = law
        lst = []
        for D in range(1, Dmax + 1):
            if logl[D] > math.log(1e15):
                lst.append((pD[D:].sum(), np.zeros((1, 4)), np.zeros((1, 4)), np.zeros((1, 4)))); break
            r, dp_, da_ = r_atoms(s, U, V, dU, dV, logl[D], rho[D], a1)
            lst.append((pD[D] * pr, r, dp_, da_))
        atoms[s] = (np.concatenate([np.atleast_1d(np.broadcast_to(a[0], (len(a[1]),))) for a in lst]),
                    np.concatenate([a[1] for a in lst]), np.concatenate([a[2] for a in lst]),
                    np.concatenate([a[3] for a in lst]))
    g = np.zeros(5); L = 0.0
    for absorb, pi in closed_classes(P):
        ss = [s for s in range(4) if pi[s] > 0]
        # key list: (prob, r, drp, dra, token(0..3 or 4=noise), nu)
        K = []
        for s in ss:
            pr, r, dp_, da_ = atoms[s]
            for x in range(3):
                px = alpha / 2 if x < 2 else 1 - alpha
                if px == 0:
                    continue
                tok = succ[s, x] if x < 2 else 4
                K.append((pi[s] * px * pr, r, dp_, da_, np.full(len(pr), tok), np.full(len(pr), 1.0 if x == 2 else 0.0)))
        kp = np.concatenate([k[0] for k in K]); kr = np.concatenate([k[1] for k in K])
        kdp = np.concatenate([k[2] for k in K]); kda = np.concatenate([k[3] for k in K])
        ktok = np.concatenate([k[4] for k in K]).astype(int); knu = np.concatenate([k[5] for k in K])
        for s1 in ss:
            pr, r, dp_, da_ = atoms[s1]
            for xc in range(3):
                px = alpha / 2 if xc < 2 else 1 - alpha
                if px == 0:
                    continue
                sig = xc < 2; aq = succ[s1, xc] if sig else 0; si = aq if sig else s1
                for n in range(len(pr)):
                    rq, dpq, daq = r[n], dp_[n], da_[n]
                    u = c2 * rq.copy()
                    if sig:
                        u[aq] += b2
                    sc = a2 * knu + kr @ u
                    w = kp * np.exp(sc - sc.max())
                    ds = np.zeros((len(kp), 5))
                    ds[:, 0] = (b2 * kdp[:, aq] if sig else 0) + c2 * (kr @ dpq + kdp @ rq)
                    ds[:, 1] = (b2 * kda[:, aq] if sig else 0) + c2 * (kr @ daq + kda @ rq)
                    ds[:, 2] = knu; ds[:, 3] = kr[:, aq] if sig else 0; ds[:, 4] = kr @ rq
                    Zw = w.sum()
                    for yc in range(3):
                        py = alpha / 2 if yc < 2 else 1 - alpha
                        if py == 0:
                            continue
                        if yc < 2:
                            yt = succ[si, yc]; ind = (ktok == yt).astype(float); by = bs
                        else:
                            ind = (ktok == 4) * 0.25; by = bn
                        Fy = (w * ind).sum() / Zw
                        dF = ((w * (ind - Fy))[:, None] * ds).sum(0) / Zw
                        wt = absorb * pi[s1] * pr[n] * px * py
                        g += wt * (-dF / (Fy + by))
                        L += wt * (-math.log((Fy + by) / (1 + 4 * bs + 4 * bn)))
    return g, L


# ------------------------------------------------------------------------------------------------ first-moment model M1
@nb.njit(cache=True)
def _fk1(f1, f2, f10, f20, tcmap, dmap, succ, alpha, G, T, ilo, sq, out):
    """first-moment (lam -> 0) forward: m0 = P(c_i), m1 = E[Y 1c], mx = E[X 1c].  out[q,i,D,0]=m0, 1=m1, 2..6=mx"""
    for q in range(4):
        m0 = np.zeros((4, G + 1)); m1 = np.zeros((4, G + 1)); mx = np.zeros((5, 4, G + 1))
        for s in range(4):
            m0[s, 1] = 0.25; m1[s, 1] = 0.25 * f10[q, s]
            for k in range(5):
                mx[k, s, 1] = 0.25 * f20[q, k, s]
        for i in range(1, T):
            if i >= ilo:
                for D in range(1, min(i, G) + 1):
                    out[q, i, D, 0] = m0[sq, D]; out[q, i, D, 1] = m1[sq, D]
                    for k in range(5):
                        out[q, i, D, 2 + k] = mx[k, sq, D]
            if i == T - 1:
                break
            n0 = np.zeros((4, G + 1)); n1 = np.zeros((4, G + 1)); nx = np.zeros((5, 4, G + 1))
            for s in range(4):
                for D in range(1, min(i, G) + 1):
                    if m0[s, D] == 0.0:
                        continue
                    tc = tcmap[i - D]; dc = dmap[D]
                    for x in range(3):
                        if x < 2:
                            s2 = succ[s, x]; D2 = 1; pr = 0.5 * alpha
                        else:
                            if alpha >= 1.0:
                                continue
                            s2 = s; D2 = D + 1 if D < G else G; pr = 1.0 - alpha
                        n0[s2, D2] += pr * m0[s, D]
                        n1[s2, D2] += pr * (m1[s, D] + m0[s, D] * f1[q, tc, s, dc, x])
                        for k in range(5):
                            nx[k, s2, D2] += pr * (mx[k, s, D] + m0[s, D] * f2[q, k, tc, s, dc, x])
            m0 = n0; m1 = n1; mx = nx


def table_M1(tab, theta, alpha, T, opts=None):
    """the finite-T FIRST-MOMENT model: per query configuration c = (s', D, cluster, x_i, y) the ratio of the exact
    conditional means, E[X|c]/E[Y|c] (no fluctuation of the key sums).  Same chain, marks and clusters as table_gT."""
    o = dict(ilo=None, cu=None, A=24, K=8, tcap=100, eps_score=0.01, stationary=False)
    if opts:
        o.update(opts)
    p, a1, a2, b2, c2 = [float(v) for v in theta]
    succ = succ_of(tab); bs, bn = bvec(alpha); ilo = T // 2 if o['ilo'] is None else o['ilo']
    scale = abs(b2) + abs(c2) + 1e-3
    cu = o['cu'] if o['cu'] else max(1e-4, min(0.05, o['eps_score'] / scale)); cv = cu / max(math.exp(a1), 1e-12)
    tmax = min(T, o['tcap'])
    G = 1 if alpha >= 1 else min(T, int(math.ceil(math.log(1e-12) / math.log(1 - alpha))) + 1)
    logl, rho = lam_D(p, a1, max(G, 2))
    dmap = np.zeros(G + 1, np.int64); dreps = [(-np.inf, 0.0, False)]
    for D in range(1, G + 1):
        if logl[D] < math.log(1e-13):
            dmap[D] = 0
        elif logl[D] > math.log(1e15):
            if not any(z for _, _, z in dreps):
                dreps.append((np.inf, 0.0, True))
            dmap[D] = [k for k, d in enumerate(dreps) if d[2]][0]
        else:
            dreps.append((logl[D], rho[D], False)); dmap[D] = len(dreps) - 1
    ND = len(dreps)
    M = mark_law(succ, alpha, p, tmax, cu, cv)
    laws = class_laws(M, tmax, o['A'], cu, cv)
    NTC = len(TC_EDGES); A = o['A']
    R = np.zeros((NTC, 4, ND, A, 4)); DRP = np.zeros_like(R); DRA = np.zeros_like(R); PR = np.zeros((NTC, 4, ND, A))
    for (k, s), law in laws.items():
        if law is None:
            continue
        pr, U, V, dU, dV = law; n = len(pr)
        for dc, (lg, rh, zero) in enumerate(dreps):
            if zero:
                PR[k, s, dc, 0] = 1.0; continue
            r, dp_, da_ = r_atoms(s, U, V, dU, dV, lg, rh, a1)
            R[k, s, dc, :n] = r; DRP[k, s, dc, :n] = dp_; DRA[k, s, dc, :n] = da_; PR[k, s, dc, :n] = pr
    tcmap = np.array([tc_of(t) for t in range(T + 1)], np.int64)
    g_out = np.zeros((T, 5)); l_out = np.zeros(T)
    for s1 in range(4):
        m = PR[:, s1] > 0
        if not m.any():
            continue
        X = R[:, s1][m]; W = PR[:, s1][m]
        lab, Cc = kmeans_w(X, W, o['K'])
        assign = -np.ones((NTC, ND, A), np.int64); assign[m] = lab
        for kk in range(len(Cc)):
            mk = lab == kk; ww = W[mk] / W[mk].sum()
            rq = (ww[:, None] * X[mk]).sum(0); dpq = (ww[:, None] * DRP[:, s1][m][mk]).sum(0)
            daq = (ww[:, None] * DRA[:, s1][m][mk]).sum(0)
            pk = np.zeros((NTC, ND))
            for tc in range(NTC):
                for dc in range(ND):
                    pk[tc, dc] = PR[tc, s1, dc][assign[tc, dc] == kk].sum()
            for xc in range(3):
                if xc == 2 and alpha >= 1:
                    continue
                px = alpha / 2 if xc < 2 else 1 - alpha
                sig = xc < 2; aq = int(succ[s1, xc]) if sig else 0; si = aq if sig else s1
                uq = c2 * rq.copy()
                if sig:
                    uq[aq] += b2
                sc_all = (R * uq).sum(-1); sref = max(0.0, float(sc_all[PR > 0].max()))
                ybq = np.array([-1, succ[si, 0], succ[si, 1], 4], np.int64)
                bq = np.array([0.0, bs, bs, bn]); py = np.array([1.0, alpha / 2, alpha / 2, 1 - alpha])
                # first-order factors via _factors at lam = 0 with a 1-point 'lam': val = prob, dual = E[w m ds]
                lam = np.zeros(1)
                val = np.zeros((4, 1, NTC, 4, ND, 3)); dual = np.zeros((4, 1, 5, NTC, 4, ND, 3))
                _factors(lam, uq, aq, sig, rq, dpq, daq, a2, b2, c2, sref, ybq, bq, R, DRP, DRA, PR, succ, val, dual, np.zeros(5))
                # E[w m]: rerun with ds replaced -- use the a2/b2.. trick: compute directly
                f1 = np.zeros((4, NTC, 4, ND, 3))
                for x in range(3):
                    nu = 1.0 if x == 2 else 0.0
                    w = PR * np.exp(a2 * nu + sc_all - sref)                    # (NTC,4,ND,A)
                    for q in range(4):
                        yb = ybq[q]
                        if yb < 0:
                            mq = np.ones(4)
                            f1[q, :, :, :, x] = w.sum(-1)
                        else:
                            if x < 2:
                                mvec = np.array([(1.0 if succ[s, x] == yb else 0.0) + bq[q] for s in range(4)])
                            elif yb == 4:
                                mvec = np.full(4, 0.25 + bq[q])
                            else:
                                mvec = np.full(4, bq[q])
                            f1[q, :, :, :, x] = w.sum(-1) * mvec[None, :, None]
                f2 = dual[:, 0]
                f10 = np.zeros((4, 4)); f20 = np.zeros((4, 5, 4))
                for s in range(4):
                    w0 = math.exp(uq[s] - sref)
                    ds = np.array([c2 * dpq[s], c2 * daq[s], 0.0, 1.0 if (sig and s == aq) else 0.0, rq[s]])
                    for q in range(4):
                        m0 = 1.0 if ybq[q] < 0 else (1.0 if s == ybq[q] else 0.0) + bq[q]
                        f10[q, s] = w0 * m0; f20[q, :, s] = w0 * m0 * ds
                out = np.zeros((4, T, G + 1, 7))
                _fk1(f1, f2, f10, f20, tcmap, dmap, succ, float(alpha), G, T, ilo, s1, out)
                for i in range(ilo, T):
                    for D in range(1, min(i, G) + 1):
                        wq = pk[tcmap[i - D], dmap[D]] * px
                        if wq == 0 or out[0, i, D, 0] == 0:
                            continue
                        P0 = out[0, i, D, 0]
                        r1 = out[0, i, D, 2:] / out[0, i, D, 1]
                        g_out[i] += wq * P0 * r1
                        l_out[i] += wq * P0 * math.log(out[0, i, D, 1] / P0)
                        for q in (1, 2, 3):
                            if py[q] == 0:
                                continue
                            g_out[i] -= wq * py[q] * P0 * out[q, i, D, 2:] / out[q, i, D, 1]
                            l_out[i] -= wq * py[q] * P0 * math.log(out[q, i, D, 1] / P0)
    l_out[ilo:] += math.log(1 + 4 * bs + 4 * bn)
    return dict(g=g_out, loss=l_out)
