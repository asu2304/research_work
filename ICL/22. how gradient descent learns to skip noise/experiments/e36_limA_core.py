"""
E36 limA -- the T -> infinity population gradient field G_inf(theta; P, alpha) of the five numbers, NO sampling.

THE LIMIT (see runs/e36_field/limA/REPORT.md for the derivation)
For p > 0 the layer-1 output r_t is a geometrically-forgetting function of the past, so the process
(z_t, N_t) [z_t = last signal token before t, N_t = sum_{k<t} e^{-p(t-k)} e_{x_k}[S]] is a stationary Markov
chain on each closed class of P, and
    r_t[S] = N_t / D(N_t),     D(N) = e^{a1} (G - 1^T N) + 1^T N,     G = sum_{d>=1} e^{-pd} = 1/(e^p - 1).
Layer 2 has no position term, so for a deep query the attention over keys becomes an expectation over an
INDEPENDENT stationary key (LLN). Writing  u_q = b2 sigma_q e_{x_q} + c2 r_q,  and the key attention
    A_q(k)  propto  pi(k) exp(<u_q, r_k>)           (k = stationary key atom (z_k, N_k))
    n_a     =  (1-a) e^{a2} / (a + (1-a) e^{a2})    (noise share of attention, the same for every query)
    Phi_q(y)=  E_{A_q}[ P(z_k, y) ]                   (attention-averaged successor probability)
the layer-2 output is F_q[y] = (1-n_a) Phi_q(y) on signal y and n_a/4 on each noise y, and
    L_inf = (1-a) l_n(a2) + a E_{q,y}[ -log((1-n_a) Phi_q(y) + b_s) ] + log(1 + 1^T b),
    G_theta = -a E_{q,y}[ w_qy (1-n_a) Cov_{A_q}( P(z_k,y), d<u_q,r_k>/dtheta ) ]   (theta in p, a1, b2, c2)
    G_a2    = -(1-a) n_a(1-n_a)/4 / (n_a/4 + b_n)  +  a E_{q,y}[ w_qy n_a (1-n_a) Phi_q(y) ]
with w_qy = 1 / ((1-n_a) Phi_q(y) + b_s).

COMPUTATION: the stationary law of (z, N) is represented by weighted atoms produced by running the chain's
forward map  N' = e^{-p}(N + e_x)  for L steps from the exact conditional mean E[N | z] (linear algebra), which
makes the window truncation error second order, O(e^{-2pL}). Atoms are enumerated exactly (3 branches per step:
noise / two successors); if their number exceeds a budget they are merged on a grid (cell h in the normalised
direction N/1^T N and in log 1^T N; merging = weighted mean of N and of dN/dp, which keeps the first moment
exactly). Truncation error is estimated by re-running with a finer grid / longer window (see `ginf(..., err=True)`).
Then L and G are evaluated EXACTLY on the atom set (double sum over query x key atoms, one GEMM).

Entry points:  ginf(theta, alpha, ...) -> dict(G (5,), L, err (5,), per_class ...);  class_eval(P, alpha, theta, ...)
"""
import itertools, math, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np

B_SIG = 0.01
NAMES = ('p', 'a1', 'a2', 'b2', 'c2')
PAIRS = list(itertools.combinations(range(4), 2))
TABLES = np.array([[list(p) for p in tab] for tab in itertools.product(PAIRS, repeat=4)])   # (1296,4,2)


def bias(alpha):
    bn = 1e-9 if alpha >= 1 else (1 - alpha) * (1 + 4 * B_SIG) / (4 * alpha)
    return B_SIG, bn


# ---------------------------------------------------------------------------------------- tables
def Pmat(tab):
    P = np.zeros((4, 4))
    for s in range(4):
        for u in tab[s]:
            P[s, u] += 0.5
    return P


def closed_classes(P):
    n = len(P)
    reach = []
    for s in range(n):
        seen, st = set(), [s]
        while st:
            u = st.pop()
            for v in np.nonzero(P[u] > 0)[0]:
                if v not in seen:
                    seen.add(int(v)); st.append(int(v))
        reach.append(seen)
    out = []
    for s in range(n):
        if s in reach[s] and all(s in reach[u] for u in reach[s]):
            c = tuple(sorted(reach[s]))
            if c not in out:
                out.append(c)
    return out


def canon_class(Pc):
    """canonical form of a k x k class matrix under relabelling"""
    k = len(Pc)
    best = None
    for perm in itertools.permutations(range(k)):
        Q = Pc[np.ix_(perm, perm)]
        key = tuple(np.round(Q * 2).astype(int).ravel())
        if best is None or key < best[0]:
            best = (key, perm)
    perm = best[1]
    return best[0], Pc[np.ix_(perm, perm)]


_CLS = None


def class_decomposition():
    """returns (classes: list of canonical k x k matrices, W (1296, n_classes) absorption weights)
    W[t, c] = P(sequence with table t ends in a closed class isomorphic to classes[c]) (first signal uniform)"""
    global _CLS
    if _CLS is not None:
        return _CLS
    keys, mats, rows = {}, [], []
    for t, tab in enumerate(TABLES):
        P = Pmat(tab)
        Pn = np.linalg.matrix_power(P, 256)
        row = {}
        for c in closed_classes(P):
            a = 0.25 * Pn[:, list(c)].sum()
            key, Pc = canon_class(P[np.ix_(c, c)])
            if key not in keys:
                keys[key] = len(mats); mats.append(Pc)
            row[keys[key]] = row.get(keys[key], 0.0) + a
        rows.append(row)
    W = np.zeros((len(TABLES), len(mats)))
    for t, row in enumerate(rows):
        for c, a in row.items():
            W[t, c] = a
    assert np.allclose(W.sum(1), 1.0)
    _CLS = (mats, W)
    return _CLS


def orbits():
    """66 relabelling orbits: (rep table index per orbit, counts, orbit id per table)"""
    canon, ids, reps, counts = {}, np.empty(len(TABLES), int), [], []
    perms = list(itertools.permutations(range(4)))
    for t, tab in enumerate(TABLES):
        key = min(tuple(tuple(sorted((p[tab[s][0]], p[tab[s][1]]))) for s in np.argsort(p)) for p in perms)
        if key not in canon:
            canon[key] = len(reps); reps.append(t); counts.append(0)
        ids[t] = canon[key]; counts[canon[key]] += 1
    return np.array(reps), np.array(counts), ids


def stationary(P):
    k = len(P)
    A = np.vstack([P.T - np.eye(k), np.ones((1, k))])
    return np.linalg.lstsq(A, np.r_[np.zeros(k), 1.0], rcond=None)[0]


# ---------------------------------------------------------------------------------------- atoms
def atoms(P, alpha, p, L=None, h=None, budget=60000, tol=1e-7, Lmax=600):
    """weighted atoms of the stationary law of (z, N, dN/dp) on an irreducible class P (k x k).
    Exact enumeration of the last L emissions on top of the exact conditional mean E[N | z] of the far past;
    if more than `budget` atoms, merge on a grid with cell h (relative). Returns dict."""
    k = len(P)
    pi = stationary(P)
    q = math.exp(-p)
    K = (1 - alpha) * np.eye(k) + alpha * P.T
    Ainv = np.linalg.inv(np.eye(k) - q * K)
    M = Ainv @ (q * alpha * np.diag(pi))          # M[z, :] = E[N 1[z]]
    dM = -Ainv @ M                                # d/dp
    if L is None:
        L = int(min(Lmax, math.ceil(0.5 * math.log(1 / tol) / p) + 1))   # e^{-2pL} <= tol
    z = np.arange(k)
    N = M / pi[:, None]
    dN = dM / pi[:, None]
    w = pi.copy()
    succ = [np.nonzero(P[s] > 0)[0] for s in range(k)]
    ns = max(len(s) for s in succ)
    SU = np.array([list(s) + [s[0]] * (ns - len(s)) for s in succ], dtype=np.int64)   # (k, ns)
    PS = np.array([np.r_[P[i, succ[i]], [0.0] * (ns - len(succ[i]))] for i in range(k)])
    nmerge = 0
    for t in range(L):
        Zs, Ns, dNs, Ws = [], [], [], []
        if alpha < 1:
            N1 = q * N
            Zs.append(z); Ns.append(N1); dNs.append(-N1 + q * dN); Ws.append(w * (1 - alpha))
        for b in range(ns):
            s = SU[z, b]
            N1 = q * (N + np.eye(k)[s])
            Zs.append(s); Ns.append(N1); dNs.append(-N1 + q * dN); Ws.append(w * alpha * PS[z, b])
        z = np.concatenate(Zs); N = np.concatenate(Ns); dN = np.concatenate(dNs); w = np.concatenate(Ws)
        keep = w > 0
        z, N, dN, w = z[keep], N[keep], dN[keep], w[keep]
        if len(w) > budget and h is not None:
            z, N, dN, w = merge(z, N, dN, w, h)
            nmerge += 1
    return dict(z=z, N=N, dN=dN, w=w, pi=pi, L=L, merged=nmerge, n=len(w))


def merge(z, N, dN, w, h):
    S = N.sum(1)
    dirn = N / S[:, None]
    cell = np.concatenate([z[:, None], np.floor(dirn[:, :-1] / h), np.floor(np.log(S) / h)[:, None]], 1).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = inv.max() + 1
    W = np.bincount(inv, w, m)
    def avg(X):
        return np.stack([np.bincount(inv, w * X[:, c], m) for c in range(X.shape[1])], 1) / W[:, None]
    Z = np.zeros(m, np.int64); Z[inv] = z
    return Z, avg(N), avg(dN), W


def layer1(at, p, a1):
    """r = N / D, and dr/dp, dr/da1 per atom"""
    N, dN = at['N'], at['dN']
    G = 1.0 / math.expm1(p)
    dG = -math.exp(p) / math.expm1(p) ** 2
    e = math.exp(a1)
    S = N.sum(1)
    D = e * (G - S) + S
    dDp = e * dG + (1 - e) * dN.sum(1)
    dDa = e * (G - S)
    r = N / D[:, None]
    drp = dN / D[:, None] - N * (dDp / D ** 2)[:, None]
    dra = -N * (dDa / D ** 2)[:, None]
    return r, drp, dra



# ------------------------------------------------------------- signal-event representation (used by class_eval)
def signal_atoms(P, alpha, p, K=None, gmax=None, h=None, budget=20000, tol=1e-7, Kmax=2000, nolast=1, gbins=16):
    """Stationary law of (z, M, dM/dp) at SIGNAL EVENTS: M = e^{-p}(e_z + N_before) = N one position after the
    signal z. Recursion over signal events: M' = e^{-p}(rho_g M + e_{z'}),  rho_g = e^{-p(g-1)},  gap g ~ Geom(alpha).
    The far past (beyond K events) is replaced by its exact conditional mean E[M | z]; 1^T M >= e^{-p} so this
    enters smoothly and the error is second order, O(e^{-2pK}). Gaps g > gmax are lumped (conditional mean of rho).
    Merging (if > budget atoms and h given): grid cell h on M, weighted mean of M and dM."""
    k = len(P)
    pi = stationary(P)
    q = math.exp(-p)
    Er = alpha / (1 - (1 - alpha) * q)                     # E[rho]
    dEr = -alpha * (1 - alpha) * q / (1 - (1 - alpha) * q) ** 2
    c, dc = q * Er, -q * Er + q * dEr
    A = np.eye(k) - c * P.T
    Mm = np.linalg.solve(A, q * np.diag(pi))               # Mm[z,:] = E[M 1[z]]
    dMm = np.linalg.solve(A, -q * np.diag(pi) + dc * P.T @ Mm)
    if K is None:
        K = int(min(Kmax, math.ceil(0.5 * math.log(1 / tol) / p) + 1))
    if alpha >= 1:
        gs, rho, drho, pg = np.array([1]), np.array([1.0]), np.array([0.0]), np.array([1.0])
    else:
        if gmax is None:   # gaps with rho = e^{-p(g-1)} below the grid scale are lumped (second-order error)
            hg = tol if h is None else min(h, 1e-2)
            gmax = int(min(60, max(1, math.ceil(math.log(1 / hg) / p) + 1)))
        g = np.arange(1, gmax + 1)
        pg = alpha * (1 - alpha) ** (g - 1)
        rho, drho = np.exp(-p * (g - 1)), -(g - 1) * np.exp(-p * (g - 1))
        # lump the tail g > gmax: conditional means of rho and d rho/dp
        tail = (1 - alpha) ** gmax
        if tail > 0:
            gt = np.arange(gmax + 1, gmax + 2000)
            pt = alpha * (1 - alpha) ** (gt - 1)
            rt = np.exp(-p * (gt - 1))
            pg = np.r_[pg, tail]
            rho = np.r_[rho, (pt * rt).sum() / pt.sum()]
            drho = np.r_[drho, (pt * -(gt - 1) * rt).sum() / pt.sum()]
        if len(pg) > gbins:   # small p: bin the gaps by rho (width 1/gbins; conditional means; second-order error)
            b = np.minimum((rho * gbins).astype(int), gbins - 1)
            m = np.bincount(b, pg, gbins); keep = m > 0
            rho = (np.bincount(b, pg * rho, gbins)[keep] / m[keep]); drho = (np.bincount(b, pg * drho, gbins)[keep] / m[keep])
            pg = m[keep]
    z = np.arange(k)
    M = Mm / pi[:, None]
    dM = dMm / pi[:, None]
    w = pi.copy()
    E = np.eye(k)
    succ = [np.nonzero(P[s] > 0)[0] for s in range(k)]
    nmerge, hmax = 0, 0.0
    for t in range(K):
        Zs, Ms, dMs, Ws = [], [], [], []
        for gi in range(len(pg)):
            Mr, dMr = rho[gi] * M, drho[gi] * M + rho[gi] * dM
            for b in range(2):
                s = np.array([succ[zz][b % len(succ[zz])] for zz in range(k)])[z]
                ps = np.array([P[zz, succ[zz][b % len(succ[zz])]] if b < len(succ[zz]) else 0.0 for zz in range(k)])[z]
                M1 = q * (Mr + E[s])
                Zs.append(s); Ms.append(M1); dMs.append(-M1 + q * dMr); Ws.append(w * pg[gi] * ps)
        z = np.concatenate(Zs); M = np.concatenate(Ms); dM = np.concatenate(dMs); w = np.concatenate(Ws)
        keep = w > 1e-300
        z, M, dM, w = z[keep], M[keep], dM[keep], w[keep]
        if h is not None and len(w) > budget and t < K - nolast:
            z, (M, dM), w, hused = _merge_to_budget(z, w, M, [M, dM], h, budget)
            hmax = max(hmax, hused)
            nmerge += 1
    return dict(z=z, M=M, dM=dM, w=w / w.sum(), pi=pi, K=K, merged=nmerge, n=len(w), hmax=hmax)


def _merge_to_budget(z, w, X, arrays, h, budget):
    """merge atoms on the grid (z, floor(X/h)); if more than `budget` cells, grow h by 1.4x until it fits"""
    while True:
        cell = np.concatenate([z[:, None], np.floor(X / h)], 1).astype(np.int64)
        Z, out, W = _group(cell, z, w, arrays)
        if len(W) <= budget:
            return Z, out, W, h
        h *= 1.4


def _group(cell, z, w, arrays):
    c = cell - cell.min(0)
    dims = c.max(0) + 1
    if np.prod(dims.astype(float)) < 2.0 ** 62:
        flat = np.ravel_multi_index(tuple(c.T), tuple(int(d) for d in dims))
        _, inv = np.unique(flat, return_inverse=True)
    else:
        _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = inv.max() + 1
    W = np.bincount(inv, w, m)
    out = []
    for X in arrays:
        out.append(np.stack([np.bincount(inv, w * X[:, c], m) for c in range(X.shape[1])], 1) / W[:, None])
    Z = np.zeros(m, np.int64); Z[inv] = z
    return Z, out, W


def key_atoms(P, alpha, theta, hr=None, tol=1e-7, dmax=None, key_budget=4000, **skw):
    """stationary KEY law: (z_k, r_k, dr/dp, dr/da1, weight). A key sits d >= 1 positions after its last signal,
    P(d) = alpha (1-alpha)^{d-1} independent of the past, and N = e^{-p(d-1)} M with (z, M) the signal-event law.
    Exact over d <= dmax ((1-alpha)^dmax <= tol); the tail d > dmax is lumped into d = dmax.
    hr: optional merge of keys on an r-grid (z, floor(r/hr))."""
    p, a1 = float(theta[0]), float(theta[1])
    sa = signal_atoms(P, alpha, p, tol=tol, **skw)
    if alpha >= 1:
        ds, pd = np.array([1]), np.array([1.0])
    else:
        if dmax is None:
            dmax = int(min(4000, math.ceil(math.log(tol) / math.log(1 - alpha)) + 1))
        ds = np.arange(1, dmax + 1)
        pd = alpha * (1 - alpha) ** (ds - 1)
        pd[-1] += (1 - alpha) ** dmax
    G = 1.0 / math.expm1(p)
    dG = -math.exp(p) / math.expm1(p) ** 2
    e = math.exp(a1)
    n = sa['n']
    sc = np.exp(-p * (ds - 1))                                     # (nd,)
    N = sc[:, None, None] * sa['M'][None]                          # (nd, n, k)
    dN = sc[:, None, None] * (sa['dM'][None] - (ds - 1)[:, None, None] * sa['M'][None])
    w = (pd[:, None] * sa['w'][None]).ravel()
    z = np.tile(sa['z'], len(ds))
    N = N.reshape(-1, N.shape[-1]); dN = dN.reshape(-1, N.shape[-1])
    S = N.sum(1)
    D = e * (G - S) + S
    dDp = e * dG + (1 - e) * dN.sum(1)
    dDa = e * (G - S)
    r = N / D[:, None]
    drp = dN / D[:, None] - N * (dDp / D ** 2)[:, None]
    dra = -N * (dDa / D ** 2)[:, None]
    keep = w > 1e-300
    z, r, drp, dra, w = z[keep], r[keep], drp[keep], dra[keep], w[keep]
    nraw = len(w)
    hr_used = 0.0
    if hr is not None:
        z, (r, drp, dra), w, hr_used = _merge_to_budget(z, w, r, [r, drp, dra], hr, key_budget)
    return dict(z=z, r=r, drp=drp, dra=dra, w=w / w.sum(), n=len(w), nraw=nraw, nsig=n, K=sa['K'],
                merged=sa['merged'], h_used=sa['hmax'], hr_used=hr_used)


# ---------------------------------------------------------------------------------------- evaluation
def class_eval(P, alpha, theta, at=None, chunk=4000, **akw):
    """L_inf and G_inf (5,) for one irreducible class P. theta = (p, a1, a2, b2, c2), p > 0."""
    p, a1, a2, b2, c2 = [float(v) for v in theta]
    k = len(P)
    if at is None:
        at = key_atoms(P, alpha, theta, **akw)
    bs, bn = bias(alpha)
    na = (1 - alpha) * math.exp(a2) / (alpha + (1 - alpha) * math.exp(a2))
    r, drp, dra = at['r'], at['drp'], at['dra']
    zk, wk = at['z'], at['w']
    Pk = P[zk]                                                     # (nk, k)  P(z_k, y)
    # key columns: [1 | Pk | R | Pk x R | dRp | Pk x dRp | dRa | Pk x dRa]
    def outer(X):
        return (Pk[:, :, None] * X[:, None, :]).reshape(len(zk), k * k)
    C = np.concatenate([np.ones((len(zk), 1)), Pk, r, outer(r), drp, outer(drp), dra, outer(dra)], 1)
    C = C * wk[:, None]
    # queries: atom x emission (noise or successor s)
    qz, qx, qrho, qsig = [], [], [], []
    nq0 = len(zk)
    idx = np.arange(nq0)
    rows = []
    if alpha < 1:
        rows.append((idx, zk, np.full(nq0, -1), wk * (1 - alpha)))
    for s in range(k):
        m = P[zk, s] > 0
        rows.append((idx[m], np.full(m.sum(), s), np.full(m.sum(), s), wk[m] * alpha * P[zk[m], s]))
    qa = np.concatenate([r_[0] for r_ in rows])                    # atom index
    qzp = np.concatenate([r_[1] for r_ in rows])                   # state after x_q (z')
    qx = np.concatenate([r_[2] for r_ in rows])                    # x_q (-1 = noise)
    qrho = np.concatenate([r_[3] for r_ in rows])
    nq = len(qa)
    sig = (qx >= 0).astype(float)
    E1 = np.eye(k)
    U = c2 * r[qa] + b2 * sig[:, None] * E1[np.maximum(qx, 0)]
    Ly = 0.0
    G = np.zeros(5)
    T = P[qzp]                                                     # target law given z' (nq, k)
    for c0 in range(0, nq, chunk):
        sl = slice(c0, c0 + chunk)
        Sc = U[sl] @ r.T
        Sc -= Sc.max(1, keepdims=True)
        Mo = np.exp(Sc) @ C                                        # (nc, ncol)
        Z = Mo[:, 0]
        o = 1
        Phi = Mo[:, o:o + k] / Z[:, None]; o += k
        ER = Mo[:, o:o + k] / Z[:, None]; o += k
        EPR = Mo[:, o:o + k * k].reshape(-1, k, k) / Z[:, None, None]; o += k * k
        EDp = Mo[:, o:o + k] / Z[:, None]; o += k
        EPDp = Mo[:, o:o + k * k].reshape(-1, k, k) / Z[:, None, None]; o += k * k
        EDa = Mo[:, o:o + k] / Z[:, None]; o += k
        EPDa = Mo[:, o:o + k * k].reshape(-1, k, k) / Z[:, None, None]; o += k * k
        CovR = EPR - Phi[:, :, None] * ER[:, None, :]              # (nc, y, a)
        CovP = EPDp - Phi[:, :, None] * EDp[:, None, :]
        CovA = EPDa - Phi[:, :, None] * EDa[:, None, :]
        Fy = (1 - na) * Phi + bs
        wy = 1.0 / Fy
        prob = alpha * qrho[sl, None] * T[sl]                      # (nc, y)
        Ly += (prob * -np.log(Fy)).sum()
        coef = prob * wy * (1 - na)                                # (nc, y)
        rq, dpq, daq, Uq = r[qa[sl]], drp[qa[sl]], dra[qa[sl]], U[sl]
        xs = np.maximum(qx[sl], 0)
        b2term = sig[sl, None] * np.take_along_axis(CovR, xs[:, None, None].repeat(k, 1), 2)[:, :, 0]
        c2term = np.einsum('na,nya->ny', rq, CovR)
        pterm = c2 * np.einsum('na,nya->ny', dpq, CovR) + np.einsum('na,nya->ny', Uq, CovP)
        aterm = c2 * np.einsum('na,nya->ny', daq, CovR) + np.einsum('na,nya->ny', Uq, CovA)
        G[0] -= (coef * pterm).sum()
        G[1] -= (coef * aterm).sum()
        G[3] -= (coef * b2term).sum()
        G[4] -= (coef * c2term).sum()
        G[2] += (prob * wy * na * (1 - na) * Phi).sum()
    if alpha < 1:
        Ly += (1 - alpha) * -math.log(na / 4 + bn)
        G[2] -= (1 - alpha) * na * (1 - na) / 4 / (na / 4 + bn)
    Ly += math.log(1 + 4 * bs + 4 * bn)
    return dict(L=Ly, G=G, n_atoms=at['n'], L_window=at['K'], merged=at['merged'], h_used=at['h_used'], hr_used=at['hr_used'])


def p0_eval(P, alpha, theta):
    """p -> 0 limit (r deterministic = alpha*pi weighted, keys indistinguishable): only a2 has a gradient"""
    bs, bn = bias(alpha)
    a2 = float(theta[2])
    na = (1 - alpha) * math.exp(a2) / (alpha + (1 - alpha) * math.exp(a2))
    pi = stationary(P)
    Fy = (1 - na) * pi + bs
    Ly = alpha * (pi * -np.log(Fy)).sum() + math.log(1 + 4 * bs + 4 * bn)
    G = np.zeros(5)
    G[2] = alpha * (pi * na * (1 - na) * pi / Fy).sum()
    if alpha < 1:
        Ly += (1 - alpha) * -math.log(na / 4 + bn)
        G[2] -= (1 - alpha) * na * (1 - na) / 4 / (na / 4 + bn)
    return dict(L=Ly, G=G)


# ---------------------------------------------------------------------------------------- table average
def ginf(theta, alpha, h=None, budget=60000, tol=1e-7, err=False, per_class=False, verbose=False, **kw):
    """table-averaged G_inf (5,) and L_inf at theta (logits), alpha.
    err=True: also re-run with a finer resolution (h/2, budget x2, tol/10) and report |difference| as error."""
    theta = np.asarray(theta, float)
    mats, W = class_decomposition()
    cw = W.mean(0)                                               # weight of each class in the table average
    res = []
    for c, Pc in enumerate(mats):
        if theta[0] <= 0:
            res.append(p0_eval(Pc, alpha, theta)); continue
        t0 = time.time()
        res.append(class_eval(Pc, alpha, theta, h=h, budget=budget, tol=tol, **kw))
        if verbose:
            print(f'  class {c} k={len(Pc)} atoms={res[-1]["n_atoms"]} L={res[-1]["L_window"]} '
                  f'merged={res[-1]["merged"]} {time.time()-t0:.1f}s', flush=True)
    G = sum(cw[c] * res[c]['G'] for c in range(len(mats)))
    L = sum(cw[c] * res[c]['L'] for c in range(len(mats)))
    out = dict(G=G, L=L, class_weights=cw)
    if per_class:
        out['class_G'] = np.array([r['G'] for r in res]); out['class_L'] = np.array([r['L'] for r in res])
        out['class_atoms'] = [r.get('n_atoms', 0) for r in res]
    if err and theta[0] > 0:
        fine = ginf(theta, alpha, h=None if h is None else h / 2, budget=2 * budget, tol=tol / 10, **kw)
        out['err'] = np.abs(fine['G'] - G); out['G_fine'] = fine['G']; out['L_err'] = abs(fine['L'] - L)
    return out


def per_table_G(class_G, W=None):
    """G per table (1296, 5) from per-class G"""
    if W is None:
        W = class_decomposition()[1]
    return W @ class_G
