"""
E36 limB -- the T -> infinity population gradient G_inf(theta; P, alpha) of all five numbers, NO sampling.

Route ("signal-relative backward tree"; independent of limA's window enumeration)
-------------------------------------------------------------------------------
Infinite stationary past, lambda = e^{-p}, eta = e^{a1}.  Positions are signal i.i.d. Bernoulli(alpha); the signal
tokens read BACKWARDS from a position form the reversed chain Q(s,s') = pi_s' P(s',s)/pi_s.  For a position t let
s_1 = last signal before t at distance d_1 (Geom(alpha) on {1,2,..}), older signals s_m at relative depth
Delta_m = d_m - d_1.  Layer 1's denominator sums the noise background in closed form:
    D_t = sum_{l>=1} lambda^l (eta + (1-eta) sigma_{t-l}) = eta lambda/(1-lambda) + (1-eta) sum_m lambda^{d_m}
so, factoring lambda^{d_1},
    rho_t := r_t[S] = (e_{s_1} + A) / (kappa(d_1) + (1-eta)(1 + |A|_1)),
    A = sum_{m>=2} lambda^{Delta_m} e_{s_m},     kappa(d_1) = eta lambda^{1-d_1}/(1-lambda).
A's law given s_1 does not depend on d_1, and d_1 enters only through the scalar kappa.

Layer 2 (LLN over keys, no position term):  f -> F(u) = E_k[e^{a2 nu + <u,rho_k>} e_{x_k}] / E_k[e^{...}],
u = b2 sigma_q e_{x_q} + c2 rho_q, and
    L_inf = sum_tables sum_classes a_C E_q[-log((F(u_q)[y] + b_y)/(1+1'b))],   G_inf = grad L_inf.
Reducible tables: average over closed classes C with absorption probabilities a_C (uniform first state).

Computation of the law of (s_1, rho):
  * A-tree, position by position (memoryless gaps): node (A, dA/dp, oldest state s, depth Delta, weight w).
    Children: next older position noise (1-alpha) or signal s' ~ Q(s,.) (alpha).
  * CLOSURE: a node is not expanded when its tail bound  w * 4 lambda^{Delta+1}/(1-lambda) < EPS; its unexplored
    tail is replaced by the exact conditional MEAN  lambda^Delta [beta Q (I-beta Q)^{-1}]_{s,.},
    beta = E lambda^G = alpha lambda/(1-(1-alpha)lambda)   (error second order in the tail; first-order bound:
    |rho_true - rho|_1 <= 2 lambda^{Delta+1}/((1-lambda) Den) <= 4 lambda^{Delta+1}/(1-lambda), uniform in eta<=1).
  * MERGE: nodes with equal (s, Delta) and A in the same grid cell (side H_A) are replaced by their weighted mean
    (their futures are identical, so the error does not grow); the L1 radius is tracked.
  * d_1 = 1..D explicit, d_1 > D lumped at D, where lambda^{D-1}/eta < EPS_RHO (|rho| <= lambda^{d_1-1}/eta) or the
    lumped mass (1-alpha)^{D-1} < 1e-16.
  * Contexts (s_1, rho) merged on a grid (side H_C) per s_1 (weighted mean of rho and of its Jacobian).
Gradient: rho enters torch as rho0 + J (theta_{p,a1} - theta0_{p,a1}) with the analytic Jacobian J = d rho/d(p,a1),
so autograd returns the exact gradient of the discretised L_inf at theta0 (a2, b2, c2 enter exactly).

Errors: radii are carried per context and turned into an a-posteriori first-order bound on L (attention-weighted,
see `evaluate(..., bound=True)`); gradient accuracy is checked by refinement (EPS, H_A, H_C halved) and by central
finite differences of L_inf.

Entry points: ginf(theta, alpha, ...) -> dict(G=5-vector, L=..., ...);   per-table: ginf_table(theta, alpha, tab).
"""
import itertools, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES, B_SIG

torch.set_num_threads(int(os.environ.get('NT', '4')))
DT = torch.float64


# ------------------------------------------------------------------------------ tables, classes, orbits
def Pmat(tab):
    P = np.zeros((4, 4))
    for s in range(4):
        for u in tab[s]:
            P[s, u] += 0.5
    return P


_SHAPES = None


def shapes():
    """66 relabelling orbits of the 1296 tables: (reps (n,4,2), counts (n,))"""
    global _SHAPES
    if _SHAPES is None:
        canon, reps, counts = {}, [], []
        perms = list(itertools.permutations(range(4)))
        for tab in TABLES:
            keys = []
            for pm in perms:
                new = [None] * 4
                for s in range(4):
                    new[pm[s]] = tuple(sorted((pm[tab[s][0]], pm[tab[s][1]])))
                keys.append(tuple(new))
            key = min(keys)
            if key not in canon:
                canon[key] = len(reps); reps.append(np.array(key)); counts.append(0)
            counts[canon[key]] += 1
        _SHAPES = (np.array(reps), np.array(counts))
    return _SHAPES


def closed_classes(P):
    """[(states tuple, absorption prob from a uniform first state, pi (4,) zero outside)]"""
    reach = []
    for s in range(4):
        stack, seen = [s], set()
        while stack:
            u = stack.pop()
            for v in np.nonzero(P[u])[0]:
                if v not in seen:
                    seen.add(int(v)); stack.append(int(v))
        reach.append(seen)
    cls = []
    for s in range(4):
        if s in reach[s] and all(s in reach[u] for u in reach[s]):
            c = tuple(sorted(reach[s]))
            if c not in cls:
                cls.append(c)
    Pn = np.linalg.matrix_power(P, 512)
    out = []
    for c in cls:
        a = 0.25 * Pn[:, list(c)].sum()
        k = len(c); Pc = P[np.ix_(c, c)]
        Mx = np.vstack([Pc.T - np.eye(k), np.ones((1, k))])
        pic = np.linalg.lstsq(Mx, np.r_[np.zeros(k), 1.0], rcond=None)[0]
        pi = np.zeros(4); pi[list(c)] = pic
        out.append((c, a, pi))
    return out


def bias_vec(alpha):
    bn = 1e-9 if alpha >= 1 else (1 - alpha) * (1 + 4 * B_SIG) / (4 * alpha)
    return B_SIG, bn


# ------------------------------------------------------------------------------ the A-tree
def tail_mean(Q, lam, alpha):
    """M = beta Q (I - beta Q)^{-1} (row s = E[sum_k lambda^{G_1+..+G_k} e_{s_k} | s_0 = s]) and
    M1 = -dM/dp (so that the tail of A1 = sum Delta lambda^Delta e is lambda^Delta (Delta M + M1))."""
    beta = alpha * lam / (1 - (1 - alpha) * lam)
    Ri = np.linalg.inv(np.eye(4) - beta * Q)
    M = beta * Q @ Ri
    dM_dbeta = Ri @ Q @ Ri
    dbeta_dp = -lam * alpha / (1 - (1 - alpha) * lam) ** 2
    M1 = -dM_dbeta * dbeta_dp
    return M, M1


def a_tree(Q, s1, lam, alpha, eps, hA, max_nodes=400000):
    """leaves of the backward A-tree given s_1. Returns arrays A (n,4), A1 (n,4), w (n,), rad (n,)."""
    M, M1 = tail_mean(Q, lam, alpha)
    A = np.zeros((1, 4)); A1 = np.zeros((1, 4)); s = np.array([s1]); w = np.array([1.0]); rad = np.zeros(1)
    leaves = []
    Delta = 0
    c_tail = 4 * lam / (1 - lam)
    while len(w):
        # closure test (tail bound of this level times weight)
        close = w * c_tail * lam ** Delta < eps
        if Delta > 4000:
            close[:] = True
        if close.any():
            ld = lam ** Delta
            leaves.append((A[close] + ld * M[s[close]], A1[close] + ld * (Delta * M[s[close]] + M1[s[close]]),
                           w[close], rad[close] + 2 * ld * lam / (1 - lam)))   # |tail - mean|_1 <= 2 lam^{D+1}/(1-lam)
        keep = ~close
        A, A1, s, w, rad = A[keep], A1[keep], s[keep], w[keep], rad[keep]
        if not len(w):
            break
        # expand to depth Delta+1
        ch_A, ch_A1, ch_s, ch_w, ch_r = [], [], [], [], []
        if alpha < 1:
            ch_A.append(A); ch_A1.append(A1); ch_s.append(s); ch_w.append(w * (1 - alpha)); ch_r.append(rad)
        ld1 = lam ** (Delta + 1)
        for sp in range(4):
            q = Q[s, sp]
            m = q > 0
            if not m.any():
                continue
            e = np.zeros(4); e[sp] = 1.0
            ch_A.append(A[m] + ld1 * e); ch_A1.append(A1[m] + (Delta + 1) * ld1 * e)
            ch_s.append(np.full(m.sum(), sp)); ch_w.append(w[m] * alpha * q[m]); ch_r.append(rad[m])
        A = np.concatenate(ch_A); A1 = np.concatenate(ch_A1); s = np.concatenate(ch_s)
        w = np.concatenate(ch_w); rad = np.concatenate(ch_r)
        Delta += 1
        # merge equal (s, grid cell of A)
        if hA > 0 and len(w) > 1:
            key = np.concatenate([s[:, None], np.floor(A / hA).astype(np.int64)], 1)
            _, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.ravel()
            n = inv.max() + 1
            if n < len(w):
                W = np.bincount(inv, w, n)
                Am = np.stack([np.bincount(inv, w * A[:, k], n) for k in range(4)], 1) / W[:, None]
                A1m = np.stack([np.bincount(inv, w * A1[:, k], n) for k in range(4)], 1) / W[:, None]
                dist = np.abs(A - Am[inv]).sum(1) + rad
                R = np.zeros(n); np.maximum.at(R, inv, dist)
                sm = np.zeros(n, np.int64); sm[inv] = s
                A, A1, s, w, rad = Am, A1m, sm, W, R
        if len(w) > max_nodes:
            raise RuntimeError(f'A-tree too large ({len(w)} nodes at depth {Delta}); raise eps/hA')
    A = np.concatenate([l[0] for l in leaves]); A1 = np.concatenate([l[1] for l in leaves])
    w = np.concatenate([l[2] for l in leaves]); rad = np.concatenate([l[3] for l in leaves])
    return A, A1, w, rad


# ------------------------------------------------------------------------------ contexts of a class
def contexts(P, pi, cls, p, a1, alpha, eps=1e-7, hA=1e-5, hC=1e-5, eps_rho=1e-9, nmax=12000):
    """law of (s_1, rho) at a stationary position of class cls.
    Returns dict: s1 (n,), w (n,), rho (n,4), J (n,4,2) [d/dp, d/da1], rad (n,)."""
    lam, eta = math.exp(-p), math.exp(a1)
    Q = np.zeros((4, 4))
    for s in cls:
        for sp in cls:
            Q[s, sp] = pi[sp] * P[sp, s] / pi[s]
    if alpha >= 1:
        Dmax = 1
    else:
        D_rho = 1 + math.ceil((math.log(1 / eps_rho) - a1) / p)
        D_mass = 1 + math.ceil(math.log(1e-16) / math.log(1 - alpha))
        Dmax = max(1, min(D_rho, D_mass))
    d1 = np.arange(1, Dmax + 1)
    pd = alpha * (1 - alpha) ** (d1 - 1.0)
    if alpha < 1:
        pd[-1] = (1 - alpha) ** (Dmax - 1.0)                     # lump d_1 >= Dmax at Dmax
    out = dict(s1=[], w=[], rho=[], J=[], rad=[])
    for s1 in cls:
        A, A1, wA, radA = a_tree(Q, s1, lam, alpha, eps, hA)
        e = np.zeros(4); e[s1] = 1.0
        V = e + A                                              # (nA,4)
        nrm = 1 + A.sum(1)
        logk = a1 + p * (d1 - 1) - math.log1p(-lam)             # log kappa(d_1)
        kap = np.exp(logk)                                      # (nd,)
        dkap_dp = kap * ((d1 - 1) - lam / (1 - lam))
        Den = kap[None, :] + (1 - eta) * nrm[:, None]           # (nA, nd)
        rho = V[:, None, :] / Den[..., None]                    # (nA, nd, 4)
        dDen_dp = dkap_dp[None, :] - (1 - eta) * A1.sum(1)[:, None]
        dDen_da1 = kap[None, :] - eta * nrm[:, None]
        Jp = -A1[:, None, :] / Den[..., None] - rho * (dDen_dp / Den)[..., None]
        Ja = -rho * (dDen_da1 / Den)[..., None]
        W = pi[s1] * wA[:, None] * pd[None, :]
        rad = 2 * radA[:, None] / Den                           # |d rho| <= 2 |dA| / Den
        if alpha < 1:   # lumped d_1 > Dmax: |rho| <= lambda^{d1-1}/eta
            rad[:, -1] += 2 * min(1.0, lam ** (Dmax - 1) / eta)
        rho = rho.reshape(-1, 4); J = np.stack([Jp, Ja], -1).reshape(-1, 4, 2)
        W = W.ravel(); rad = rad.ravel()
        h = hC
        while hC > 0 and len(W) > 1:
            key = np.floor(rho / h).astype(np.int64)
            _, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.ravel(); n = inv.max() + 1
            Ws = np.bincount(inv, W, n)
            rm = np.stack([np.bincount(inv, W * rho[:, k], n) for k in range(4)], 1) / Ws[:, None]
            Jm = np.stack([np.stack([np.bincount(inv, W * J[:, k, l], n) for l in range(2)], -1)
                           for k in range(4)], 1) / Ws[:, None, None]
            dist = np.abs(rho - rm[inv]).sum(1) + rad
            R = np.zeros(n); np.maximum.at(R, inv, dist)
            rho, J, W, rad = rm, Jm, Ws, R
            if len(W) * len(cls) <= nmax:
                break
            h *= 2                                              # adaptive coarsening (radius tracks the error)
        keep = W > 0
        out['s1'].append(np.full(keep.sum(), s1)); out['w'].append(W[keep]); out['rho'].append(rho[keep])
        out['J'].append(J[keep]); out['rad'].append(rad[keep])
    return {k: np.concatenate(v) for k, v in out.items()}


# ------------------------------------------------------------------------------ layer 2 in the limit
def class_loss(th, th0, ctx, P, alpha, bound=False, chunk=None):
    """sum over queries of q-weight * -log(F[y]+b_y)  (class-conditional expectation; weights sum to 1).
    th: torch (5,) leaf; th0: numpy (5,) the linearisation point for rho."""
    bs, bn = bias_vec(alpha)
    s1 = torch.as_tensor(ctx['s1']); w = torch.as_tensor(ctx['w'], dtype=DT)
    R = torch.as_tensor(ctx['rho'], dtype=DT) + torch.as_tensor(ctx['J'], dtype=DT) @ \
        (th[:2] - torch.as_tensor(th0[:2], dtype=DT))
    Pt = torch.as_tensor(P, dtype=DT)
    a2, b2, c2 = th[2], th[3], th[4]
    # key masses (Nc,5): signal y, lumped noise
    Mk = torch.cat([w[:, None] * alpha * Pt[s1], (w * (1 - alpha))[:, None] * torch.exp(a2)], 1)
    # queries: type noise (x_q noise) and type v (x_q = v signal)
    eye = torch.eye(4, dtype=DT)
    rad = torch.as_tensor(ctx['rad'], dtype=DT)
    U_list, QW_list, TG_list, RQ_list = [], [], [], []
    if alpha < 1:
        U_list.append(c2 * R); RQ_list.append(rad)
        QW_list.append(w * (1 - alpha))
        TG_list.append(torch.cat([alpha * Pt[s1], torch.full((len(w), 1), 1 - alpha, dtype=DT)], 1))
    for v in range(4):
        pv = Pt[s1, v]
        m = pv > 0
        if not bool(m.any()):
            continue
        U_list.append(b2 * eye[v][None, :] + c2 * R[m]); RQ_list.append(rad[m])
        QW_list.append(w[m] * alpha * pv[m])
        TG_list.append(torch.cat([alpha * Pt[v].expand(int(m.sum()), 4),
                                  torch.full((int(m.sum()), 1), 1 - alpha, dtype=DT)], 1))
    U = torch.cat(U_list); QW = torch.cat(QW_list); TG = torch.cat(TG_list); RQ = torch.cat(RQ_list)
    bvec = torch.tensor([bs] * 4 + [bn], dtype=DT)
    total = 0.0
    errb = 0.0
    if chunk is None:
        chunk = max(1, int(3e7 // max(len(w), 1)))             # <= ~0.25 GB per score block
    for i in range(0, len(U), chunk):
        S = U[i:i + chunk] @ R.T                                 # (nq, Nc) score minus a2 nu
        S = S - S.max(1, keepdim=True).values
        E = torch.exp(S)
        NY = E @ Mk                                             # (nq,5)
        Z = NY.sum(1, keepdim=True)
        F = NY / Z
        F = torch.cat([F[:, :4], F[:, 4:] / 4], 1)              # per noise token
        nll = -torch.log(F + bvec)
        total = total + (QW[i:i + chunk, None] * TG[i:i + chunk] * nll).sum()
        if bound:
            with torch.no_grad():
                # a-posteriori first-order bound: |d score(q,k)| <= (|b2| + |c2|) rad_k + |c2| rad_q (|rho|_1<=1);
                # |d log F_y| <= 2 * attention-weighted mean of |d score| (first order); readout factor F/(F+b) <= 1
                Att = E * Mk.sum(1)[None, :] / Z
                ds = (abs(float(b2)) + abs(float(c2))) * (Att @ rad) + abs(float(c2)) * RQ[i:i + chunk]
                errb += float((QW[i:i + chunk] * 2 * ds).sum())
    return total, errb


def ginf_class(theta, alpha, P, cls, a_c, pi, eps=1e-7, hA=1e-5, hC=1e-5, bound=False):
    th0 = np.asarray(theta, float)
    ctx = contexts(P, pi, cls, th0[0], th0[1], alpha, eps=eps, hA=hA, hC=hC)
    th = torch.tensor(th0, dtype=DT, requires_grad=True)
    L, eb = class_loss(th, th0, ctx, P, alpha, bound=bound)
    L.backward()
    return float(L), th.grad.numpy().copy(), len(ctx['w']), eb, float(ctx['rad'].max())


def ginf_table(theta, alpha, tab, **kw):
    P = Pmat(tab)
    L = 0.0; G = np.zeros(5); n = 0; eb = 0.0; rmax = 0.0
    for cls, a_c, pi in closed_classes(P):
        l, g, nc, e, r = ginf_class(theta, alpha, P, cls, a_c, pi, **kw)
        L += a_c * l; G += a_c * g; n += nc; eb += a_c * e; rmax = max(rmax, r)
    return L, G, n, eb, rmax


def ginf(theta, alpha, per_orbit=False, **kw):
    """table-averaged G_inf (5,), L_inf; theta in logits [p,a1,a2,b2,c2], p > 0."""
    theta = np.asarray(theta, float)
    if theta[0] <= 0:
        return ginf_p0(theta, alpha)
    reps, counts = shapes()
    bs, bn = bias_vec(alpha)
    const = math.log(1 + 4 * bs + 4 * bn)
    Ls, Gs, ns, ebs, rms = [], [], [], [], []
    for tab in reps:
        L, G, n, eb, rm = ginf_table(theta, alpha, tab, **kw)
        Ls.append(L); Gs.append(G); ns.append(n); ebs.append(eb); rms.append(rm)
    wt = counts / counts.sum()
    Ls, Gs = np.array(Ls), np.array(Gs)
    out = dict(L=float(wt @ Ls + const), G=wt @ Gs, n_ctx_max=int(max(ns)), n_ctx_mean=float(np.mean(ns)),
               err_L_bound=float(wt @ np.array(ebs)), rad_max=float(max(rms)))
    if per_orbit:
        out.update(L_orbit=Ls + const, G_orbit=Gs, counts=counts)
    return out


# ------------------------------------------------------------------------------ p <= 0 (degenerate limit)
def ginf_p0(theta, alpha):
    """p <= 0: r_t -> its long-run mean for every key and query (same vector), so b2, c2, p, a1 have zero limit
    gradient (covariance law: constant feature) and F[y] = zeta pi_y (signal), (1-zeta)/4 (each noise),
    zeta = alpha/(alpha + (1-alpha) e^{a2}).  G_a2 = zeta(1-zeta)[alpha sum_y pi_y^2/(zeta pi_y + b) - (1-alpha)/(1-zeta+4b_n)].
    At theta = 0 this equals -P_a(inf) = alpha(1-alpha)[G_s - G_n]."""
    reps, counts = shapes()
    bs, bn = bias_vec(alpha)
    a2 = float(theta[2])
    zeta = alpha / (alpha + (1 - alpha) * math.exp(a2))
    Ga = []; Ls = []
    for tab in reps:
        P = Pmat(tab)
        g = 0.0; L = 0.0
        for cls, a_c, pi in closed_classes(P):
            sig = sum(pi[y] ** 2 / (zeta * pi[y] + bs) for y in cls)
            nz = (1 - alpha) / (1 - zeta + 4 * bn) if alpha < 1 else 0.0
            g += a_c * zeta * (1 - zeta) * (alpha * sig - nz)
            L += a_c * (alpha * sum(-pi[y] * math.log(zeta * pi[y] + bs) for y in cls)
                        + ((1 - alpha) * -math.log((1 - zeta) / 4 + bn) if alpha < 1 else 0.0))
        Ga.append(g); Ls.append(L)
    wt = counts / counts.sum()
    G = np.zeros(5); G[2] = wt @ np.array(Ga)
    return dict(L=float(wt @ np.array(Ls) + math.log(1 + 4 * bs + 4 * bn)), G=G, n_ctx_max=0, n_ctx_mean=0,
                err_L_bound=0.0, rad_max=0.0)


if __name__ == '__main__':
    th = [float(x) for x in sys.argv[1:6]] if len(sys.argv) > 5 else [2.315, -7.862, -3.074, 6.941, 4.098]
    al = float(sys.argv[6]) if len(sys.argv) > 6 else 0.6
    t0 = time.time()
    r = ginf(th, al)
    print(r, time.time() - t0)
