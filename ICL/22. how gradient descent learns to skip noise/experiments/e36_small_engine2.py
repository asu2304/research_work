"""
E36 small, engine 2 -- EXACT IN (p, a2), linear in (a1, b2, c2).

Base point theta0 = (p, 0, a2, 0, 0).  Layer 1 is the deterministic geometric average (as in
e36_small_engine), layer 2 attends with weights  A_j = eps^{nu_j} / Z,  eps = e^{a2},
Z = N - (1 - eps) n  (n = noise count among the N keys).  So every derivative integrand is
    w^ew k^ek Z^-ez * (polynomial in the running statistics),   w = 1/(eps^{[y noise]} k / Z + b_y),
i.e. a smooth function of the noise count n times a polynomial.  Expanding that function in
u = n - nbar(k) (nbar = exact conditional mean of n given the target count k, taken from the DP)
to order MJ turns it into moments E[n^i * poly * 1[z,k]], which the moment DP propagates exactly.
The truncation error is O((sd(n)(1-eps)/Z)^(MJ+1)) ~ 1e-7 relative and is reported (MJ vs MJ-1).

Tilted-measure algebra (A = layer-2 attention at theta0, phi_j = 1[x_j = y]):
    E_A[X]      = ( S(X) - (1-eps) S(nu X) ) / Z,     E_A[phi X] = eps^{[y noise]} S^phi(X) / Z,  f = E_A[phi]
    Cov(phi,X)  = E_A[phi X] - f E_A[X]
    k3(phi,X,Y) = Cov(phi,XY) - E_A[X] Cov(phi,Y) - E_A[Y] Cov(phi,X)
    dl/da       = -w Cov(phi, s^a);   d2l/dadb = -w [Cov(phi, s^ab) + k3(phi, s^a, s^b)] + w^2 Cov(phi,s^a) Cov(phi,s^b)
Score directions are those of e36_small_engine (they do not depend on a2).

cheap=True computes G (all five) and every H entry EXCEPT (b2,b2), (b2,c2), (c2,c2) (those need
products of two key sums; cheap=False adds them, ~10x slower).

Entry point: run(p, a2, alpha, T=100, TS=50, tables=None, cheap=True, MJ=5)
"""
import itertools, math, os, sys, time
from collections import defaultdict
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e36_small_engine import SP, expand, orbits, Pmat, layer1_coeffs, TABLES, B_SIG

torch.set_num_threads(int(os.environ.get('NTH', '4')))
DT = torch.float64

VN = []
def _v(name):
    VN.append(name); return len(VN) - 1
R = [_v(f'R{s}') for s in range(4)]
D = [_v(f'D{s}') for s in range(4)]
NC = _v('n')
KS = {}
for nm in ('B', 'BN', 'M', 'MG', 'BG', 'BGN', 'MA', 'BA', 'BAN'):
    KS[nm] = [_v(f'{nm}{s}') for s in range(4)]
QP = {}
for nm in ('BQ', 'BQN', 'MQ'):
    for s in range(4):
        for s2 in range(s, 4):
            QP[(nm, s, s2)] = _v(f'{nm}{s}{s2}')
def Qv(nm, s, s2):
    return QP[(nm, min(s, s2), max(s, s2))]
# second-order (third-derivative) key sums, used only with eps = 1 (a2 = 0):
#   GR_{s,s2} = sum_j g_j[s] r_j[s2]   AR_{s,s2} = sum_j nubar_j r_j[s] r_j[s2]   C3_{s,s2,s3} = sum_j r r r
GRV = {}
for nm in ('BGR', 'MGR'):
    for s in range(4):
        for s2 in range(4):
            GRV[(nm, s, s2)] = _v(f'{nm}{s}{s2}')
ARV = {}
for nm in ('BAR', 'MAR'):
    for s in range(4):
        for s2 in range(s, 4):
            ARV[(nm, s, s2)] = _v(f'{nm}{s}{s2}')
C3V = {}
for nm in ('BC3', 'MC3'):
    for tr in itertools.combinations_with_replacement(range(4), 3):
        C3V[(nm,) + tr] = _v(nm + ''.join(map(str, tr)))
NV = len(VN)
TOKEN_CLASSES = [(a, phi, 0) for a in range(4) for phi in (0, 1)] + [(None, 0, 1), (None, 1, 1)]


def substitution(a, phi, nu):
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
            nb_r = nb_r + T_((R[s], R[s2]), -1.0)
        inc = {'B': r, 'BN': r if nu else None, 'M': r if phi else None, 'MG': g if phi else None, 'BG': g,
               'BGN': g if nu else None, 'MA': nb_r if phi else None, 'BA': nb_r, 'BAN': nb_r if nu else None}
        for nm, x in inc.items():
            sub[KS[nm][s]] = T_((KS[nm][s],)) + (x if x is not None else SP())
    sub[NC] = T_((NC,)) + (T_((), 1.0) if nu else SP())
    for (nm, s, s2), vi in QP.items():
        on = nm == 'BQ' or (nm == 'BQN' and nu) or (nm == 'MQ' and phi)
        sub[vi] = T_((vi,)) + (T_((R[s], R[s2])) if on else SP())
    for (nm, s, s2), vi in GRV.items():
        on = nm == 'BGR' or phi
        inc = T_((D[s], R[s2]), -1.0) + T_((R[s], R[s2]), 1.0, (0, 0, 1))
        sub[vi] = T_((vi,)) + (inc if on else SP())
    for (nm, s, s2), vi in ARV.items():
        on = nm == 'BAR' or phi
        inc = T_((R[s], R[s2]))
        for s3 in range(4):
            inc = inc + T_((R[s], R[s2], R[s3]), -1.0)
        sub[vi] = T_((vi,)) + (inc if on else SP())
    for key, vi in C3V.items():
        on = key[0] == 'BC3' or phi
        sub[vi] = T_((vi,)) + (T_((R[key[1]], R[key[2]], R[key[3]])) if on else SP())
    return sub


def init_values(a, phi, nu):
    val = np.zeros(NV)
    for s in range(4):
        e = 1.0 if a == s else 0.0
        val[R[s]] = e; val[D[s]] = e
        val[KS['B'][s]] = e; val[KS['M'][s]] = phi * e
    val[NC] = nu
    for (nm, s, s2), vi in QP.items():
        e = (1.0 if a == s else 0.0) * (1.0 if a == s2 else 0.0)
        val[vi] = e if (nm == 'BQ' or (nm == 'MQ' and phi)) else 0.0
    for key, vi in C3V.items():
        e = float(all(a == q for q in key[1:]))
        val[vi] = e if (key[0] == 'BC3' or phi) else 0.0
    return val                                          # GR, AR start at 0 (g_0 = 0, nubar r_0 = 0)


# ------------------------------------------------------------------ query polynomials
class QPoly:
    """{(mono, ew, ek, ez): coef}:  coef * w^ew * k^ek * Z^-ez * mono"""
    def __init__(self, d=None):
        self.d = d if d is not None else {}

    @staticmethod
    def v(i, c=1.0):
        return QPoly({((i,), 0, 0, 0): c})

    @staticmethod
    def c(c, ew=0, ek=0, ez=0):
        return QPoly({((), ew, ek, ez): c})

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
        for (m1, w1, k1, z1), c1 in self.d.items():
            for (m2, w2, k2, z2), c2 in o.d.items():
                k = (tuple(sorted(m1 + m2)), w1 + w2, k1 + k2, z1 + z2)
                out[k] = out.get(k, 0.0) + c1 * c2
        return QPoly(out)
    __rmul__ = __mul__

    def clean(self):
        return QPoly({k: v for k, v in self.d.items() if v != 0.0})


ZERO = QPoly()
ONE = QPoly.c(1.0)
W = QPoly.c(1.0, 1, 0, 0)
IZ = QPoly.c(1.0, 0, 0, 1)
KK = QPoly.c(1.0, 0, 1, 0)


class Feat:
    """per-key feature = sum_i coef_i (query QPoly) * keyfeat_i"""
    def __init__(self, d=None):
        self.d = d if d is not None else {}

    @staticmethod
    def k(name, coef=None):
        return Feat({name: coef if coef is not None else ONE})

    def __add__(self, o):
        out = dict(self.d)
        for k, v in o.d.items():
            out[k] = out[k] + v if k in out else v
        return Feat(out)

    def scale(self, q):
        return Feat({k: v * q for k, v in self.d.items()})

    def __mul__(self, o):
        out = Feat()
        for k1, c1 in self.d.items():
            for k2, c2 in o.d.items():
                out = out + Feat({kmul(k1, k2): c1 * c2})
        return out


def kmul(k1, k2):
    if k1 == '1':
        return k2
    if k2 == '1':
        return k1
    if k1 == 'nu' and k2 == 'nu':
        return 'nu'
    if k1 == 'nu' and k2[0] == 'r':
        return ('rN', k2[1])
    if k2 == 'nu' and k1[0] == 'r':
        return ('rN', k1[1])
    if k1[0] == 'r' and k2[0] == 'r':
        return ('Q', min(k1[1], k2[1]), max(k1[1], k2[1]))
    if k2[0] == 'r' and k1[0] in ('g', 'A', 'Q'):
        k1, k2 = k2, k1
    if k1[0] == 'r' and k2[0] == 'g':
        return ('GR', k2[1], k1[1])
    if k1[0] == 'r' and k2[0] == 'A':
        return ('AR', min(k1[1], k2[1]), max(k1[1], k2[1]))
    if k1[0] == 'r' and k2[0] == 'Q':
        return ('C3',) + tuple(sorted((k1[1], k2[1], k2[2])))
    raise NotImplementedError((k1, k2))


class Ctx:
    def __init__(self, N, yn, eps):
        self.N, self.yn, self.eps = float(N), yn, eps
        self.ce = eps if yn else 1.0                     # eps^{[y noise]}

    def S(self, k):
        if k == '1':
            return QPoly.c(self.N)
        if k == 'nu':
            return QPoly.v(NC)
        if k[0] == 'r':
            return QPoly.v(KS['B'][k[1]])
        if k[0] == 'rN':
            return QPoly.v(KS['BN'][k[1]])
        if k[0] == 'g':
            return QPoly.v(KS['BG'][k[1]])
        if k[0] == 'A':
            return QPoly.v(KS['BA'][k[1]])
        if k[0] == 'Q':
            return QPoly.v(Qv('BQ', k[1], k[2]))
        if k[0] == 'GR':
            return QPoly.v(GRV[('BGR', k[1], k[2])])
        if k[0] == 'AR':
            return QPoly.v(ARV[('BAR', k[1], k[2])])
        if k[0] == 'C3':
            return QPoly.v(C3V[('BC3',) + k[1:]])
        raise KeyError(k)

    def SN(self, k):                                     # S(nu * feat)
        if k in ('1', 'nu'):
            return QPoly.v(NC)
        if k[0] in ('r', 'rN'):
            return QPoly.v(KS['BN'][k[1]])
        if k[0] == 'g':
            return QPoly.v(KS['BGN'][k[1]])
        if k[0] == 'A':
            return QPoly.v(KS['BAN'][k[1]])
        if k[0] == 'Q':
            return QPoly.v(Qv('BQN', k[1], k[2]))
        raise KeyError(k)

    def SP_(self, k):                                    # S^phi(feat)
        yn = float(self.yn)
        if k == '1':
            return KK
        if k == 'nu':
            return KK * yn
        if k[0] == 'r':
            return QPoly.v(KS['M'][k[1]])
        if k[0] == 'rN':
            return QPoly.v(KS['M'][k[1]], yn)
        if k[0] == 'g':
            return QPoly.v(KS['MG'][k[1]])
        if k[0] == 'A':
            return QPoly.v(KS['MA'][k[1]])
        if k[0] == 'Q':
            return QPoly.v(Qv('MQ', k[1], k[2]))
        if k[0] == 'GR':
            return QPoly.v(GRV[('MGR', k[1], k[2])])
        if k[0] == 'AR':
            return QPoly.v(ARV[('MAR', k[1], k[2])])
        if k[0] == 'C3':
            return QPoly.v(C3V[('MC3',) + k[1:]])
        raise KeyError(k)

    def EA(self, F):
        out = ZERO
        for k, c in F.d.items():
            if self.eps == 1.0:
                out = out + c * self.S(k) * IZ
            else:
                out = out + c * (self.S(k) - self.SN(k) * (1 - self.eps)) * IZ
        return out

    def EAphi(self, F):
        out = ZERO
        for k, c in F.d.items():
            out = out + c * self.SP_(k) * IZ * self.ce
        return out

    def f(self):
        return KK * IZ * self.ce

    def cov(self, F):
        return self.EAphi(F) - self.f() * self.EA(F)

    def k3(self, X, Y):
        return self.cov(X * Y) - self.EA(X) * self.cov(Y) - self.EA(Y) * self.cov(X)


def integrands(N, yn, v, dbarN, eps, cheap=True):
    C = Ctx(N, yn, eps)
    Rq = lambda s: QPoly.v(R[s])
    sumR = ZERO
    for s in range(4):
        sumR = sumR + Rq(s)
    nu = Feat.k('nu')
    Y = Feat()
    Ypc = Feat()
    Yac = Feat()
    for s in range(4):
        gq = QPoly.v(D[s], -1.0) + Rq(s) * dbarN
        Y = Y + Feat.k(('r', s), Rq(s))
        Ypc = Ypc + Feat.k(('r', s), gq) + Feat.k(('g', s), Rq(s))
        Yac = Yac + Feat.k(('r', s), (ONE - sumR) * Rq(s) * (-1.0)) + Feat.k(('A', s), Rq(s) * (-1.0))
    out = {}
    cnu, cY = C.cov(nu), C.cov(Y)
    out['G_a2'] = W * cnu * (-1.0)
    out['G_c2'] = W * cY * (-1.0)
    out['H_pc2'] = W * C.cov(Ypc) * (-1.0)
    out['H_a1c2'] = W * C.cov(Yac) * (-1.0)
    out['H_a2a2'] = W * C.k3(nu, nu) * (-1.0) + W * W * cnu * cnu
    out['H_a2c2'] = W * C.k3(nu, Y) * (-1.0) + W * W * cnu * cY
    if not cheap:
        out['H_c2c2'] = W * C.k3(Y, Y) * (-1.0) + W * W * cY * cY
    if v is not None:
        X = Feat.k(('r', v))
        cX = C.cov(X)
        out['G_b2'] = W * cX * (-1.0)
        out['H_pb2'] = W * C.cov(Feat.k(('g', v))) * (-1.0)
        out['H_a1b2'] = W * C.cov(Feat.k(('A', v))) * (1.0)
        out['H_a2b2'] = W * C.k3(nu, X) * (-1.0) + W * W * cnu * cX
        if not cheap:
            out['H_b2b2'] = W * C.k3(X, X) * (-1.0) + W * W * cX * cX
            out['H_b2c2'] = W * C.k3(X, Y) * (-1.0) + W * W * cX * cY
    return {k: v.clean() for k, v in out.items()}


def integrands_second(N, yn, v, dbarN):
    """third derivatives T_{i x y} (i in p, a1; x, y in a1, b2, c2) at (p, 0, 0, 0, 0)  (eps = 1).
    s^p = s^a1 = 0 there, so  T_ixy = -w [Cov(phi, s^ixy) + k3(phi, s^ix, s^y) + k3(phi, s^iy, s^x)]
                                        + w^2 [Cov(phi, s^ix) Cov(phi, s^y) + Cov(phi, s^iy) Cov(phi, s^x)]"""
    C = Ctx(N, yn, 1.0)
    Rq = lambda s: QPoly.v(R[s])
    sumR = ZERO
    for s in range(4):
        sumR = sumR + Rq(s)
    nbN = ONE - sumR
    gN = lambda s: QPoly.v(D[s], -1.0) + Rq(s) * dbarN
    sum_gN = ZERO
    for s in range(4):
        sum_gN = sum_gN + gN(s)
    qa = lambda s: nbN * Rq(s) * (-1.0)                               # d r_N[s] / d a1
    qpa = lambda s: sum_gN * Rq(s) - nbN * gN(s)                      # d2 r_N[s] / dp da1
    qaa = lambda s: nbN * (ONE - sumR * 2.0) * Rq(s)                  # d2 r_N[s] / da1^2
    kr = lambda s: Feat.k(('r', s))
    kg = lambda s: Feat.k(('g', s))
    ka = lambda s: Feat.k(('A', s), QPoly.c(-1.0))                    # key d r_j[s] / d a1 = -nubar r
    def kpa(s):                                                       # key d2 r_j[s] / dp da1
        F = Feat.k(('g', s), QPoly.c(-1.0))
        for s2 in range(4):
            F = F + Feat.k(('GR', s2, s)) + Feat.k(('GR', s, s2))
        return F
    def kaa(s):                                                       # key d2 r_j[s] / da1^2
        F = kr(s)
        for s2 in range(4):
            F = F + Feat.k(('Q', min(s, s2), max(s, s2)), QPoly.c(-3.0))
            for s3 in range(4):
                F = F + Feat.k(('C3',) + tuple(sorted((s, s2, s3))), QPoly.c(2.0))
        return F
    sc, spc, sac, spac, saac = Feat(), Feat(), Feat(), Feat(), Feat()
    for s in range(4):
        sc = sc + kr(s).scale(Rq(s))
        spc = spc + kr(s).scale(gN(s)) + kg(s).scale(Rq(s))
        sac = sac + kr(s).scale(qa(s)) + ka(s).scale(Rq(s))
        spac = spac + kr(s).scale(qpa(s)) + kg(s).scale(qa(s)) + ka(s).scale(gN(s)) + kpa(s).scale(Rq(s))
        saac = saac + kr(s).scale(qaa(s)) + ka(s).scale(qa(s) * 2.0) + kaa(s).scale(Rq(s))
    def T3(six, sy, siy, sx):
        return (W * (C.k3(six, sy) + C.k3(siy, sx)) * (-1.0)
                + W * W * (C.cov(six) * C.cov(sy) + C.cov(siy) * C.cov(sx)))
    out = {}
    out['T_pcc'] = T3(spc, sc, spc, sc)
    out['T_acc'] = T3(sac, sc, sac, sc)
    out['T_pac'] = W * C.cov(spac) * (-1.0)
    out['T_aac'] = W * C.cov(saac) * (-1.0)
    if v is not None:
        sb, spb, sab = kr(v), kg(v), ka(v)
        out['T_pbb'] = T3(spb, sb, spb, sb)
        out['T_abb'] = T3(sab, sb, sab, sb)
        out['T_pbc'] = T3(spb, sc, spc, sb)
        out['T_abc'] = T3(sab, sc, sac, sb)
        out['T_pab'] = W * C.cov(kpa(v)) * (-1.0)
        out['T_aab'] = W * C.cov(kaa(v)) * (-1.0)
    return {k: q.clean() for k, q in out.items()}


VDEP = {'T_pbb', 'T_abb', 'T_pbc', 'T_abc', 'T_pab', 'T_aab', 'G_b2', 'H_pb2', 'H_a1b2', 'H_a2b2', 'H_b2b2', 'H_b2c2'}
PAIR = {'pb2': ('p', 'b2'), 'pc2': ('p', 'c2'), 'a1b2': ('a1', 'b2'), 'a1c2': ('a1', 'c2'), 'a2a2': ('a2', 'a2'),
        'a2b2': ('a2', 'b2'), 'a2c2': ('a2', 'c2'), 'b2b2': ('b2', 'b2'), 'b2c2': ('b2', 'c2'), 'c2c2': ('c2', 'c2')}
IX = dict(p=0, a1=1, a2=2, b2=3, c2=4)

_STRUCT = {}


def build_integrands(N, yn, v, dbarN, eps, cheap):
    if cheap == 'second':
        return integrands_second(N, yn, v, dbarN)
    return integrands(N, yn, v, dbarN, eps, cheap)


def structure(cheap, MJ):
    key = (cheap, MJ)
    if key in _STRUCT:
        return _STRUCT[key]
    t0 = time.time()
    roots = set()
    for yn in (0, 1):
        for v in (None, 0, 1, 2, 3):
            for qp in build_integrands(60, yn, v, 1.0, 0.5, cheap).values():
                for (m, ew, ek, ez) in qp.d:
                    for i in range(MJ + 1):
                        roots.add(tuple(sorted(m + (NC,) * i)))
    subs = {tc: substitution(*tc) for tc in TOKEN_CLASSES}
    caches = {tc: {} for tc in TOKEN_CLASSES}
    seen = set(roots); stack = list(roots); exps = {}
    while stack:
        mu = stack.pop()
        for tc in TOKEN_CLASSES:
            ex = expand(mu, subs[tc], caches[tc])
            exps[(tc, mu)] = ex
            for nu_ in ex.d:
                if nu_ not in seen:
                    seen.add(nu_); stack.append(nu_)
    monos = sorted(seen, key=lambda m: (len(m), m))
    idx = {m: i for i, m in enumerate(monos)}
    upd = {}
    for tc in TOKEN_CLASSES:
        per = defaultdict(lambda: ([], [], []))
        for mu in monos:
            for nu_, cd in exps[(tc, mu)].d.items():
                for ce, val in cd.items():
                    if val != 0.0:
                        r, c, vv = per[ce]
                        r.append(idx[mu]); c.append(idx[nu_]); vv.append(val)
        upd[tc] = {ce: (np.array(r), np.array(c), np.array(vv)) for ce, (r, c, vv) in per.items()}
    S = dict(monos=monos, idx=idx, upd=upd, build_s=time.time() - t0)
    _STRUCT[key] = S
    return S


def umat(S, tc, coef, M):
    rs, cs, vs = [], [], []
    for ce, (r, c, v) in S['upd'][tc].items():
        cv = coef(ce)
        if cv == 0.0:
            continue
        rs.append(r); cs.append(c); vs.append(v * cv)
    r = np.concatenate(rs); c = np.concatenate(cs); v = np.concatenate(vs)
    return torch.sparse_coo_tensor(np.stack([r, c]), v, (M, M), dtype=DT).coalesce().to_sparse_csr()


def series_h(sig, MJ, kk, nbar, N, eps, yn, by):
    """Taylor coefficients in u = n - nbar of w^ew k^ek Z^-ez; arrays (MJ+1, n, K)"""
    ew, ek, ez = sig
    c = 1.0 - eps
    Zb = N - c * nbar                                     # (n,K)
    iz = torch.stack([c ** m / Zb ** (m + 1) for m in range(MJ + 1)])        # 1/Z series
    ce = eps if yn else 1.0
    f = ce * kk * iz
    def mul(a, b):
        out = torch.zeros_like(a)
        for m in range(MJ + 1):
            out[m] = sum(a[j] * b[m - j] for j in range(m + 1))
        return out
    w = torch.zeros_like(f)
    d0 = by + f[0]
    w[0] = 1.0 / d0
    for m in range(1, MJ + 1):
        w[m] = -sum(f[j] * w[m - j] for j in range(1, m + 1)) / d0
    h = torch.zeros_like(f); h[0] = kk ** ek * torch.ones_like(Zb)
    for _ in range(ew):
        h = mul(h, w)
    for _ in range(ez):
        h = mul(h, iz)
    return h


def run(p, a2, alpha, T=100, TS=50, tables=None, cheap=True, MJ=5, verbose=False):
    S = structure(cheap, MJ)
    monos, idx = S['monos'], S['idx']
    M = len(monos)
    if tables is None:
        tables, _ = orbits()
    n = len(tables)
    eps = math.exp(a2)
    Ps = np.stack([Pmat(t) for t in tables])
    Pext = np.concatenate([np.full((n, 1, 4), 0.25), Ps], 1)
    bn = 1e-9 if alpha >= 1 else (1 - alpha) * (1 + 4 * B_SIG) / (4 * alpha)
    rho, kap, dbar = layer1_coeffs(p, T)
    K = T + 1
    ents = None
    res, trunc = {}, {}
    resL = np.zeros(n)
    binom = [[math.comb(m, i) for i in range(MJ + 1)] for m in range(MJ + 1)]
    i1, iN = idx[()], idx.get((NC,))
    npow = [idx.get(tuple(sorted((NC,) * i))) for i in range(MJ + 2)]
    def mono_vals(val):
        return np.array([np.prod([val[i] for i in m]) if m else 1.0 for m in monos])
    ytargets = [(y, 0) for y in range(4)] + ([(4, 1)] if alpha < 1 else [])
    for (y, yn) in ytargets:
        by = bn if yn else B_SIG
        mult = 4.0 if yn else 1.0
        m = torch.zeros(M, n, 5, K, dtype=DT)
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
        P1 = np.zeros((n, 5))
        for z in range(5):
            P1[:, z] = alpha * (Pext[:, z, y] if not yn else 0) + ((1 - alpha) / 4 if yn else 0)
        Lv = np.zeros((n, 5, 5))
        for v in range(4):
            nxt = alpha * Ps[:, v, y] if not yn else np.full(n, (1 - alpha) / 4)
            Lv[:, :, v] = alpha * Pext[:, :, v] * nxt[:, None]
        Lv[:, :, 4] = (1 - alpha) * P1
        labs = {None: torch.as_tensor(Lv.sum(2), dtype=DT)}
        for v in range(4):
            labs[v] = torch.as_tensor(Lv[:, :, v], dtype=DT)
        kk_all = torch.arange(K, dtype=DT)
        for t in range(1, T):
            L_ = t + 1
            mm = m[..., :L_]
            if t >= TS:
                N = t
                kk = kk_all[:L_][None, :].expand(n, L_)
                mass = mm[i1].sum(1)
                if iN is None:                                       # eps = 1: expansion point irrelevant
                    nbar = torch.zeros_like(mass)
                else:
                    nbar = torch.where(mass > 0, mm[iN].sum(1) / torch.where(mass > 0, mass, torch.ones_like(mass)),
                                       torch.zeros_like(mass))                              # (n,K)
                f0 = kk / (N - (1 - eps) * nbar) * (eps if yn else 1.0)
                resL += mult * torch.einsum('nz,nzk,nk->n', labs[None], mm[i1], -torch.log(f0 + by)).numpy() / (T - TS)
                hcache = {}
                Bcache = {}
                def Bser(sig):
                    if sig not in Bcache:
                        h = series_h(sig, MJ, kk, nbar, N, eps, yn, by)
                        Bm = torch.zeros_like(h)
                        Bm1 = torch.zeros_like(h)
                        for i in range(MJ + 1):
                            for mm_ in range(i, MJ + 1):
                                term = h[mm_] * binom[mm_][i] * (-nbar) ** (mm_ - i)
                                Bm[i] += term
                                if mm_ < MJ:
                                    Bm1[i] += term
                        Bcache[sig] = (Bm, Bm1)
                    return Bcache[sig]
                for v in [None, 0, 1, 2, 3]:
                    ig = build_integrands(N, yn, v, float(dbar[N]), eps, cheap)
                    if ents is None:
                        ents = sorted(set(build_integrands(N, 0, 0, 1.0, eps, cheap)))
                        for e in ents:
                            res[e] = np.zeros(n); trunc[e] = np.zeros(n)
                    mz = torch.einsum('nz,mnzk->mnk', labs[v], mm)
                    for e, qp in ig.items():
                        if (v is None) == (e in VDEP):
                            continue
                        acc = torch.zeros(n, dtype=DT); acc1 = torch.zeros(n, dtype=DT)
                        bysig = defaultdict(list)
                        for (mono, ew, ek, ez), c in qp.d.items():
                            bysig[(ew, ek, ez)].append((mono, c))
                        for sig, lst in bysig.items():
                            Bm, Bm1 = Bser(sig)
                            for i in range(MJ + 1):
                                rows = [idx[tuple(sorted(mono + (NC,) * i))] for mono, c in lst]
                                cs = torch.as_tensor([c for mono, c in lst], dtype=DT)
                                g = torch.einsum('r,rnk->nk', cs, mz[rows])
                                acc += (Bm[i] * g).sum(1)
                                acc1 += (Bm1[i] * g).sum(1)
                        res[e] += mult * acc.numpy() / (T - TS)
                        trunc[e] += mult * (acc - acc1).numpy() / (T - TS)
            if t == T - 1:
                break
            coef = lambda ce: rho[t] ** ce[0] * kap[t] ** ce[1] * dbar[t] ** ce[2]
            new = torch.zeros(M, n, 5, K, dtype=DT)
            for (a, phi, nu_) in TOKEN_CLASSES:
                if a is not None:
                    if phi != (1 if (not yn and a == y) else 0):
                        continue
                    pr = torch.as_tensor(alpha * Pext[:, :, a], dtype=DT)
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
                out = umat(S, (a, phi, nu_), coef, M) @ src
                if a is not None:
                    new[:, :, a + 1, phi:phi + L_] += out.reshape(M, n, L_)
                else:
                    new[..., phi:phi + L_] += out.reshape(M, n, 5, L_)
            m = new
    G = np.zeros((n, 5)); H = np.full((n, 5, 5), np.nan); TR = np.zeros((n, 5, 5)); TG = np.zeros((n, 5))
    for i in (0, 1):
        for j in (0, 1, 2):
            H[:, i, j] = H[:, j, i] = 0.0                       # gating at b2 = c2 = 0 (exact)
    if cheap == 'second':
        Tn = {e: res[e] for e in ents}
        return dict(T=Tn, trunc=trunc, M=M)
    for e in ents:
        if e.startswith('G_'):
            G[:, IX[e[2:]]] = res[e]; TG[:, IX[e[2:]]] = trunc[e]
        else:
            a_, b_ = PAIR[e[2:]]
            H[:, IX[a_], IX[b_]] = H[:, IX[b_], IX[a_]] = res[e]
            TR[:, IX[a_], IX[b_]] = TR[:, IX[b_], IX[a_]] = trunc[e]
    return dict(G=G, H=H, L=resL + math.log(1 + 4 * B_SIG + 4 * bn), trunc_G=TG, trunc_H=TR, M=M)


if __name__ == '__main__':
    for cheap, MJ in ((True, 4), (False, 4), ('second', 0)):
        S = structure(cheap, MJ)
        print('cheap', cheap, 'monomials', len(S['monos']), 'nnz', [sum(len(r) for r, c, v in S['upd'][tc].values()) for tc in TOKEN_CLASSES])
