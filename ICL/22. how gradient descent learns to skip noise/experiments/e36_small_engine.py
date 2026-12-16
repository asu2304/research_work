"""
E36 small -- EXACT (no sampling) gradient G and Hessian H of the expected loss at the base point
theta0 = (p, 0, 0, 0, 0), for ANY p >= 0 (p = 0 gives the requested H(0)).  The early-training
estimate is then the expansion "exact in p, linear in the rest":

    G(theta) ~= G(theta0) + H(theta0) . (0, a1, a2, b2, c2)            (theta0 = (p,0,0,0,0))

WHY THIS IS EXACT.  At theta0 layer 2 attends uniformly (f_i = count histogram of the keys) and
layer 1 is the deterministic geometric average  r_t = sum_{k<t} e^{-p(t-k)} e_{x_k} / Z_t
(Z_t = sum_{d=1}^t e^{-pd}), an AFFINE running state:  R_{t+1} = rho_t R_t + kappa_t e_{x_t}.
Its p-derivative  g_t = d r_t/dp = -(DR_t - dbar_t R_t)  uses DR_t = sum_k A1(t,k)(t-k) e_{x_k},
DR_{t+1} = rho_t (DR_t + R_t) + kappa_t e_{x_t}; its a1-derivative on signal slots is
-(1 - sum_S R_t) R_t[S].  Every derivative of the per-query loss  -log(f_i[y] + b_y)  at theta0 is
w^m * (polynomial in R_N, DR_N, the noise count n and key-sums sum_j feat(r_j)),  w = 1/(k/N + b_y),
k = count of the target among the keys.  Emitting a token maps every monomial of these
variables to a polynomial of them (substitution is affine-with-polynomial-increments), so the set of
monomials reachable from the integrands is finite and the "moment DP"
        m_t[mu, z, k] = E[ mu(vars_t) 1[state = z, count_y = k] ]
propagates EXACTLY by matrices (one per token class and t).  z = Markov state (none, 0..3).

Hessian integrand (A = uniform layer-2 attention over keys j < N, phi_j = 1[x_j = y]):
    d2 l / da db = -w [ Cov_A(phi, s^{ab}) + k3_A(phi, s^a, s^b) ] + w^2 Cov_A(phi, s^a) Cov_A(phi, s^b)
    k3(phi, X, Y) = Cov(phi, XY) - Xbar Cov(phi, Y) - Ybar Cov(phi, X)
    s^{a2}_j = nu_j,  s^{b2}_j = sigma_N r_j[x_N],  s^{c2}_j = <r_N, r_j>_S
    s^{p b2}_j = sigma_N g_j[x_N],  s^{a1 b2}_j = -sigma_N nubar_j r_j[x_N],
    s^{p c2}_j = <g_N, r_j> + <r_N, g_j>,  s^{a1 c2}_j = -(nubar_N + nubar_j) <r_N, r_j>,  nubar = 1 - sum_S r
    (p, a1 enter only through b2, c2 => H[p|a1, p|a1|a2] = 0 exactly at theta0: gating).

Entry points:  run(p, alpha, T=100, TS=50, tables=None) -> dict(G (n,5), H (n,5,5), L (n,)) per table.
"""
import itertools, math, os, sys, time
from collections import defaultdict
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(int(os.environ.get('NTH', '4')))
DT = torch.float64
B_SIG = 0.01
PAIRS = list(itertools.combinations(range(4), 2))
TABLES = np.array([[list(p) for p in tab] for tab in itertools.product(PAIRS, repeat=4)])   # (1296,4,2)

# ------------------------------------------------------------------------------- variables
VN = []
def _v(name):
    VN.append(name); return len(VN) - 1
R = [_v(f'R{s}') for s in range(4)]          # layer-1 output r_N[s] (state, s in S)
D = [_v(f'D{s}') for s in range(4)]          # DR_N[s] = sum_k A1(N,k) (N-k) 1[x_k = s]
NC = _v('n')                                 # noise count among keys
KS = {}                                      # key sums
for nm in ('B', 'M', 'BN', 'BG', 'MG', 'BA', 'MA'):
    KS[nm] = [_v(f'{nm}{s}') for s in range(4)]
QP = {}
for nm in ('BQ', 'MQ'):
    for s in range(4):
        for s2 in range(s, 4):
            QP[(nm, s, s2)] = _v(f'{nm}{s}{s2}')
def Q(nm, s, s2):
    return QP[(nm, min(s, s2), max(s, s2))]
NV = len(VN)

# coefficient symbols: (e_rho, e_kappa, e_d) exponent triples
ONEC = (0, 0, 0)


def _cmul(c1, c2):
    out = defaultdict(float)
    for k1, v1 in c1.items():
        for k2, v2 in c2.items():
            out[(k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2])] += v1 * v2
    return out


class SP:
    """polynomial in the DP variables with symbolic coefficients in (rho, kappa, d): {mono: {ce: val}}"""
    def __init__(self, d=None):
        self.d = d if d is not None else {}

    @staticmethod
    def term(mono, val=1.0, ce=ONEC):
        return SP({tuple(sorted(mono)): {ce: val}})

    def __add__(self, o):
        out = {m: dict(c) for m, c in self.d.items()}
        for m, c in o.d.items():
            t = out.setdefault(m, {})
            for k, v in c.items():
                t[k] = t.get(k, 0.0) + v
        return SP(out)

    def __mul__(self, o):
        out = {}
        for m1, c1 in self.d.items():
            for m2, c2 in o.d.items():
                m = tuple(sorted(m1 + m2))
                t = out.setdefault(m, defaultdict(float))
                for k, v in _cmul(c1, c2).items():
                    t[k] += v
        return SP({m: dict(c) for m, c in out.items()})


def substitution(a, phi, nu):
    """token class: a in 0..3 (signal) or None (noise); phi = 1[token = target y]; nu = 1[noise].
    Returns list sub[var] = SP (simultaneous substitution, key t uses the PRE-update state)."""
    sub = [None] * NV
    T_ = SP.term
    for s in range(4):
        da = 1.0 if a == s else 0.0
        sub[R[s]] = T_((R[s],), 1.0, (1, 0, 0)) + (T_((), da, (0, 1, 0)) if da else SP())
        sub[D[s]] = T_((D[s],), 1.0, (1, 0, 0)) + T_((R[s],), 1.0, (1, 0, 0)) + (T_((), da, (0, 1, 0)) if da else SP())
        r = T_((R[s],))
        g = T_((D[s],), -1.0) + T_((R[s],), 1.0, (0, 0, 1))
        nb_r = T_((R[s],))
        for s2 in range(4):
            nb_r = nb_r + T_((R[s], R[s2]), -1.0)          # (1 - sum R) R_s
        sub[KS['B'][s]] = T_((KS['B'][s],)) + r
        sub[KS['M'][s]] = T_((KS['M'][s],)) + (r if phi else SP())
        sub[KS['BN'][s]] = T_((KS['BN'][s],)) + (r if nu else SP())
        sub[KS['BG'][s]] = T_((KS['BG'][s],)) + g
        sub[KS['MG'][s]] = T_((KS['MG'][s],)) + (g if phi else SP())
        sub[KS['BA'][s]] = T_((KS['BA'][s],)) + nb_r
        sub[KS['MA'][s]] = T_((KS['MA'][s],)) + (nb_r if phi else SP())
    sub[NC] = T_((NC,)) + (T_((), 1.0) if nu else SP())
    for (nm, s, s2), vi in QP.items():
        inc = T_((R[s], R[s2]))
        sub[vi] = T_((vi,)) + (inc if (nm == 'BQ' or phi) else SP())
    return sub


TOKEN_CLASSES = [(a, phi, 0) for a in range(4) for phi in (0, 1)] + [(None, 0, 1), (None, 1, 1)]


def expand(mono, sub, cache):
    if mono in cache:
        return cache[mono]
    if len(mono) == 0:
        res = SP.term(())
    elif len(mono) == 1:
        res = sub[mono[0]]
    else:
        h = len(mono) // 2
        res = expand(mono[:h], sub, cache) * expand(mono[h:], sub, cache)
    cache[mono] = res
    return res


# ------------------------------------------------------------------------------- integrands
class QPoly:
    """query-time polynomial: {(mono, ew, ef): coef}  (w = 1/(f+b_y), f = k/N)"""
    def __init__(self, d=None):
        self.d = d if d is not None else {}

    @staticmethod
    def v(i, c=1.0):
        return QPoly({((i,), 0, 0): c})

    @staticmethod
    def c(c, ew=0, ef=0):
        return QPoly({((), ew, ef): c})

    def __add__(self, o):
        out = dict(self.d)
        for k, v in o.d.items():
            out[k] = out.get(k, 0.0) + v
        return QPoly(out)

    def __sub__(self, o):
        return self + o * (-1.0)

    def __mul__(self, o):
        if not isinstance(o, QPoly):
            return QPoly({k: v * o for k, v in self.d.items()})
        out = {}
        for (m1, w1, f1), c1 in self.d.items():
            for (m2, w2, f2), c2 in o.d.items():
                k = (tuple(sorted(m1 + m2)), w1 + w2, f1 + f2)
                out[k] = out.get(k, 0.0) + c1 * c2
        return QPoly(out)
    __rmul__ = __mul__


W = QPoly.c(1.0, 1, 0)
Fq = QPoly.c(1.0, 0, 1)
ZERO = QPoly()

ENTRIES = ['G_a2', 'G_b2', 'G_c2', 'H_pb2', 'H_pc2', 'H_a1b2', 'H_a1c2',
           'H_a2a2', 'H_a2b2', 'H_a2c2', 'H_b2b2', 'H_b2c2', 'H_c2c2']
VDEP = {'G_b2', 'H_pb2', 'H_a1b2', 'H_a2b2', 'H_b2b2', 'H_b2c2'}     # need the query token v (signal)


def integrands(N, yn, v, dbarN):
    """dict entry -> QPoly for query position N, target noise flag yn, query token v (0..3, or None)."""
    N = float(N)
    Vr = lambda s: QPoly.v(R[s])
    K = lambda nm, s: QPoly.v(KS[nm][s])
    nvar = QPoly.v(NC)
    cov_nu = Fq * float(yn) - Fq * nvar * (1.0 / N)
    covY_num = ZERO
    Ybar = ZERO
    for s in range(4):
        covY_num = covY_num + Vr(s) * (K('M', s) - Fq * K('B', s))
        Ybar = Ybar + Vr(s) * K('B', s) * (1.0 / N)
    covY = covY_num * (1.0 / N)
    sumR = ZERO
    for s in range(4):
        sumR = sumR + Vr(s)
    out = {}
    out['G_a2'] = W * cov_nu * (-1.0)
    out['G_c2'] = W * covY * (-1.0)
    gN = lambda s: QPoly.v(D[s], -1.0) + Vr(s) * dbarN
    hpc = ZERO
    hac = ZERO
    for s in range(4):
        hpc = hpc + gN(s) * (K('M', s) - Fq * K('B', s)) + Vr(s) * (K('MG', s) - Fq * K('BG', s))
        hac = hac + Vr(s) * (K('MA', s) - Fq * K('BA', s))
    hac = hac + (QPoly.c(1.0) - sumR) * covY_num
    out['H_pc2'] = W * hpc * (-1.0 / N)
    out['H_a1c2'] = W * hac * (1.0 / N)
    out['H_a2a2'] = W * cov_nu * (QPoly.c(1.0) - nvar * (2.0 / N)) * (-1.0) + W * W * cov_nu * cov_nu
    ynM = lambda s: K('M', s) * float(yn)
    a2c2_in = ZERO
    for s in range(4):
        a2c2_in = a2c2_in + Vr(s) * (ynM(s) - Fq * K('BN', s)) * (1.0 / N)
    a2c2_in = a2c2_in - nvar * covY * (1.0 / N) - Ybar * cov_nu
    out['H_a2c2'] = W * a2c2_in * (-1.0) + W * W * cov_nu * covY
    c2c2_in = ZERO
    for s in range(4):
        for s2 in range(4):
            c2c2_in = c2c2_in + Vr(s) * Vr(s2) * (QPoly.v(Q('MQ', s, s2)) - Fq * QPoly.v(Q('BQ', s, s2))) * (1.0 / N)
    c2c2_in = c2c2_in - Ybar * covY * 2.0
    out['H_c2c2'] = W * c2c2_in * (-1.0) + W * W * covY * covY
    if v is not None:
        covR = (K('M', v) - Fq * K('B', v)) * (1.0 / N)
        Bbar = K('B', v) * (1.0 / N)
        out['G_b2'] = W * covR * (-1.0)
        out['H_pb2'] = W * (K('MG', v) - Fq * K('BG', v)) * (-1.0 / N)
        out['H_a1b2'] = W * (K('MA', v) - Fq * K('BA', v)) * (1.0 / N)
        a2b2_in = (ynM(v) - Fq * K('BN', v)) * (1.0 / N) - nvar * covR * (1.0 / N) - Bbar * cov_nu
        out['H_a2b2'] = W * a2b2_in * (-1.0) + W * W * cov_nu * covR
        b2b2_in = (QPoly.v(Q('MQ', v, v)) - Fq * QPoly.v(Q('BQ', v, v))) * (1.0 / N) - Bbar * covR * 2.0
        out['H_b2b2'] = W * b2b2_in * (-1.0) + W * W * covR * covR
        b2c2_in = ZERO
        for s in range(4):
            b2c2_in = b2c2_in + Vr(s) * (QPoly.v(Q('MQ', v, s)) - Fq * QPoly.v(Q('BQ', v, s))) * (1.0 / N)
        b2c2_in = b2c2_in - Bbar * covY - Ybar * covR
        out['H_b2c2'] = W * b2c2_in * (-1.0) + W * W * covR * covY
    for k in list(out):
        out[k] = QPoly({kk: vv for kk, vv in out[k].d.items() if vv != 0.0})
    return out


# ------------------------------------------------------------------------------- closure + matrices
_STRUCT = {}


def structure():
    """monomial list (closure of all integrand monomials) and, per token class, the symbolic update
    as {ce: (rows, cols, vals)} with new[mu] = sum_nu coef(rho,kappa,d) old[nu]."""
    if 'S' in _STRUCT:
        return _STRUCT['S']
    t0 = time.time()
    roots = set()
    for yn in (0, 1):
        for v in (None, 0, 1, 2, 3):
            for e, qp in integrands(60, yn, v, 1.0).items():
                for (m, ew, ef) in qp.d:
                    roots.add(m)
    subs = {tc: substitution(*tc) for tc in TOKEN_CLASSES}
    caches = {tc: {} for tc in TOKEN_CLASSES}
    monos = sorted(roots, key=lambda m: (len(m), m))
    seen = set(monos)
    stack = list(monos)
    exps = {}
    while stack:
        mu = stack.pop()
        for tc in TOKEN_CLASSES:
            ex = expand(mu, subs[tc], caches[tc])
            exps[(tc, mu)] = ex
            for nu in ex.d:
                if nu not in seen:
                    seen.add(nu); stack.append(nu)
    monos = sorted(seen, key=lambda m: (len(m), m))
    idx = {m: i for i, m in enumerate(monos)}
    upd = {}
    for tc in TOKEN_CLASSES:
        per = defaultdict(lambda: ([], [], []))
        for mu in monos:
            for nu, cd in exps[(tc, mu)].d.items():
                for ce, val in cd.items():
                    if val != 0.0:
                        r, c, vv = per[ce]
                        r.append(idx[mu]); c.append(idx[nu]); vv.append(val)
        upd[tc] = {ce: (np.array(r), np.array(c), np.array(vv)) for ce, (r, c, vv) in per.items()}
    S = dict(monos=monos, idx=idx, upd=upd, build_s=time.time() - t0)
    _STRUCT['S'] = S
    return S


def init_values(a, phi, nu):
    """variable values after emitting x_0 = a (key 0 attends to itself: r_0 = e_{x0}, g_0 = 0)"""
    val = np.zeros(NV)
    for s in range(4):
        e = 1.0 if a == s else 0.0
        val[R[s]] = e; val[D[s]] = e
        val[KS['B'][s]] = e; val[KS['M'][s]] = phi * e
    val[NC] = nu
    for (nm, s, s2), vi in QP.items():
        e = (1.0 if a == s else 0.0) * (1.0 if a == s2 else 0.0)
        val[vi] = e if (nm == 'BQ' or phi) else 0.0
    return val


def layer1_coeffs(p, T):
    """rho_t, kappa_t, dbar_t for t = 0..T (index t: update from time t to t+1; dbar_t at time t)"""
    q = math.exp(-p)
    Z = np.zeros(T + 2); ZD = np.zeros(T + 2)
    for t in range(1, T + 2):
        Z[t] = q * (Z[t - 1] + 1.0)
        ZD[t] = q * (ZD[t - 1] + Z[t - 1] + 1.0)
    rho = np.zeros(T + 1); kap = np.zeros(T + 1); dbar = np.zeros(T + 2)
    for t in range(0, T + 1):
        rho[t] = q * Z[t] / Z[t + 1]
        kap[t] = q / Z[t + 1]
    dbar[1:] = ZD[1:] / Z[1:]
    return rho, kap, dbar


def Pmat(tab):
    P = np.zeros((4, 4))
    for s in range(4):
        for u in tab[s]:
            P[s, u] += 0.5
    return P


def orbits():
    """representatives (as (4,2) tables) and orbit sizes of the 1296 tables under signal relabelling"""
    key = {}
    for tab in TABLES:
        P = Pmat(tab)
        best = None
        for perm in itertools.permutations(range(4)):
            pm = list(perm)
            Qm = np.zeros((4, 4)); Qm[np.ix_(pm, pm)] = P
            k = tuple((2 * Qm).astype(int).ravel())
            best = k if best is None or k < best else best
        key.setdefault(best, []).append(tab)
    reps = np.array([v[0] for v in key.values()]); sizes = np.array([len(v) for v in key.values()])
    return reps, sizes


def run(p, alpha, T=100, TS=50, tables=None, entries=ENTRIES, per_query=False, verbose=False):
    """Exact G (a2,b2,c2 components), H entries and loss at theta0 = (p,0,0,0,0), per table.
    tables: (n,4,2) successor lists (default: the 66 orbit representatives).
    Returns dict(G (n,5), H (n,5,5), L (n,), [per-query arrays])."""
    S = structure()
    monos, idx = S['monos'], S['idx']
    M = len(monos)
    if tables is None:
        tables, _ = orbits()
    n = len(tables)
    Ps = np.stack([Pmat(t) for t in tables])
    Pext = np.concatenate([np.full((n, 1, 4), 0.25), Ps], 1)               # (n,5,4): z=none,0..3 -> a
    bn = 1e-9 if alpha >= 1 else (1 - alpha) * (1 + 4 * B_SIG) / (4 * alpha)
    rho, kap, dbar = layer1_coeffs(p, T)
    K = T + 1
    res = {e: np.zeros((n, T)) for e in entries}
    res['L'] = np.zeros((n, T))
    # monomial value table for initial conditions
    def mono_vals(val):
        return np.array([np.prod([val[i] for i in m]) if m else 1.0 for m in monos])
    ytargets = [(y, 0) for y in range(4)] + ([(4, 1)] if alpha < 1 else [])
    for (y, yn) in ytargets:
        by = bn if yn else B_SIG
        mult = 4.0 if yn else 1.0
        # token classes for this target, with emission probabilities from z
        m = torch.zeros(M, n, 5, K, dtype=DT)
        # t = 0 : emit x_0 from z = none
        for a in range(4):
            phi = 1 if (not yn and a == y) else 0
            mv = torch.as_tensor(mono_vals(init_values(a, phi, 0)), dtype=DT)
            m[:, :, a + 1, phi] += alpha / 4 * mv[:, None]
        if alpha < 1:
            if yn:
                m[:, :, 0, 1] += (1 - alpha) / 4 * torch.as_tensor(mono_vals(init_values(None, 1, 1)), dtype=DT)[:, None]
                m[:, :, 0, 0] += 3 * (1 - alpha) / 4 * torch.as_tensor(mono_vals(init_values(None, 0, 1)), dtype=DT)[:, None]
            else:
                m[:, :, 0, 0] += (1 - alpha) * torch.as_tensor(mono_vals(init_values(None, 0, 1)), dtype=DT)[:, None]
        # label law at a query: L(z, v, y) for v in 0..3 and v = noise (all four together)
        P1 = np.zeros((n, 5))                                              # P(next = y | state z)
        for z in range(5):
            P1[:, z] = alpha * (Pext[:, z, y] if not yn else 0) + ((1 - alpha) / 4 if yn else 0)
        Lv = np.zeros((n, 5, 5))                                           # [table, z, v(0..3, 4=noise)]
        for v in range(4):
            nxt = alpha * Ps[:, v, y] if not yn else np.full(n, (1 - alpha) / 4)
            Lv[:, :, v] = alpha * Pext[:, :, v] * nxt[:, None]
        Lv[:, :, 4] = (1 - alpha) * P1
        Lmarg = torch.as_tensor(Lv.sum(2), dtype=DT)                       # (n,5)
        Lsig = torch.as_tensor(Lv[:, :, :4], dtype=DT)
        kk = torch.arange(K, dtype=DT)
        for t in range(1, T):
            L_ = t + 1                                                     # k in [0, t]
            if t >= TS:
                N = t
                f = kk[:L_] / N
                w = 1.0 / (f + by)
                mm = m[..., :L_]
                res['L'][:, t] += mult * torch.einsum('nz,nzk,k->n', Lmarg, mm[0], -torch.log(f + by)).numpy()
                for v in [None, 0, 1, 2, 3]:
                    ig = integrands(N, yn, v, float(dbar[N]))
                    lab = Lmarg if v is None else Lsig[:, :, v]
                    for e in entries:
                        if e not in ig:
                            continue
                        if (v is None) == (e in VDEP):
                            continue
                        wt = defaultdict(lambda: torch.zeros(L_, dtype=DT))
                        for (mono, ew, ef), c in ig[e].d.items():
                            wt[idx[mono]] = wt[idx[mono]] + c * w ** ew * f ** ef
                        rows = list(wt.keys())
                        Wm = torch.stack([wt[r] for r in rows])                # (nm, L_)
                        val = torch.einsum('mk,nz,mnzk->n', Wm, lab, mm[rows])
                        res[e][:, t] += mult * val.numpy()
            if t == T - 1:
                break
            # ---- emit x_t
            coef = lambda ce: rho[t] ** ce[0] * kap[t] ** ce[1] * dbar[t] ** ce[2]
            new = torch.zeros(M, n, 5, K, dtype=DT)
            mm = m[..., :L_]
            for (a, phi, nu) in TOKEN_CLASSES:
                if a is not None:
                    if phi != (1 if (not yn and a == y) else 0):
                        continue
                    pr = torch.as_tensor(alpha * Pext[:, :, a], dtype=DT)     # (n,5)
                    src = torch.einsum('nz,mnzk->mnk', pr, mm).reshape(M, -1)
                else:
                    if alpha >= 1:
                        continue
                    if yn:
                        pw = (1 - alpha) / 4 if phi else 3 * (1 - alpha) / 4
                    else:
                        if phi:
                            continue
                        pw = 1 - alpha
                    src = (pw * mm).reshape(M, -1)
                U = umat((a, phi, nu), t, coef, M)
                out = (U @ src)
                if a is not None:
                    out = out.reshape(M, n, L_)
                    new[:, :, a + 1, phi:phi + L_] += out
                else:
                    out = out.reshape(M, n, 5, L_)
                    new[..., phi:phi + L_] += out
            m = new
            if verbose and t % 20 == 0:
                print(f'   y={y} t={t}', flush=True)
    out = {}
    W_ = np.zeros(T); W_[TS:T] = 1.0 / (T - TS)
    G = np.zeros((n, 5)); H = np.zeros((n, 5, 5))
    ix = dict(p=0, a1=1, a2=2, b2=3, c2=4)
    for e in entries:
        tot = res[e] @ W_
        if e.startswith('G_'):
            G[:, ix[e[2:]]] = tot
        else:
            nm = e[2:]
            a_, b_ = {'pb2': ('p', 'b2'), 'pc2': ('p', 'c2'), 'a1b2': ('a1', 'b2'), 'a1c2': ('a1', 'c2'),
                      'a2a2': ('a2', 'a2'), 'a2b2': ('a2', 'b2'), 'a2c2': ('a2', 'c2'), 'b2b2': ('b2', 'b2'),
                      'b2c2': ('b2', 'c2'), 'c2c2': ('c2', 'c2')}[nm]
            H[:, ix[a_], ix[b_]] = tot; H[:, ix[b_], ix[a_]] = tot
    out = dict(G=G, H=H, L=res['L'] @ W_ + math.log(1 + 4 * B_SIG + 4 * bn))
    if per_query:
        out['per_query'] = res
    return out


_U = {}


def mono_key(i):
    return i


def umat(tc, t, coef, M):
    """sparse (CSR) update matrix of token class tc at time t"""
    S = structure()
    parts = S['upd'][tc]
    rs, cs, vs = [], [], []
    for ce, (r, c, v) in parts.items():
        cv = coef(ce)
        if cv == 0.0:
            continue
        rs.append(r); cs.append(c); vs.append(v * cv)
    r = np.concatenate(rs); c = np.concatenate(cs); v = np.concatenate(vs)
    U = torch.sparse_coo_tensor(np.stack([r, c]), v, (M, M), dtype=DT).coalesce()
    return U.to_sparse_csr()


if __name__ == '__main__':
    S = structure()
    print('monomials', len(S['monos']), 'build', round(S['build_s'], 1), 's')
    for tc in TOKEN_CLASSES:
        print(tc, sum(len(r) for r, c, v in S['upd'][tc].values()))
