"""
E35 c2_expand -- leading asymptotics of the c2 pull P_c(T) at theta = 0.

Reduction (runs/e35_theory/c2_expand/REPORT.md):
  E vote_i = M_i + O(ln^2 i / i^2),   M_i := E[ Cov_{j<i}( r(x_j), G_j ) ]       ("mean-field" functional)
  r(x) = mu_x / (mu_x + b_x)   (all 8 tokens),   g(x) = mu_x 1[x signal],   G_j = (1/j) sum_{k<j} g(x_k), G_0 = g(x_0).
  M_i = ( Gam * H_{i-1} + beta ) / i + O(ln i / i^2)
  beta = Burn0 + Burn1 - Hgam - gam0 - Gam - Gam'
All quantities are 5-state (state-before-token: 0..3 signal, 4 = "no state yet") matrix expressions.

Functions:
  table_objects(succ, alpha)   -> dict of matrices/vectors for one table
  constants(succ, alpha)       -> Gam, beta and the named pieces
  exact_MF(tables, alpha, T)   -> exact M_i, i < T (O(T) recursion), vectorised over tables
"""
import os, sys, math, json, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES, B_SIG, bias, recurrent_classes

# composite Gauss-Legendre on [0,1], geometrically refined towards z = 1 (the resolvent (I - zA)^-1 varies on the
# scale alpha * spectral-gap near z = 1, so a single 64-node rule is inaccurate for small alpha)
_x, _w = np.polynomial.legendre.leggauss(12)
_br = np.r_[1 - 0.5 ** np.arange(0, 42), 1.0]
GL_X = np.concatenate([lo + (hi - lo) * 0.5 * (_x + 1) for lo, hi in zip(_br[:-1], _br[1:])])
GL_W = np.concatenate([(hi - lo) * 0.5 * _w for lo, hi in zip(_br[:-1], _br[1:])])


def stationary(succ):
    """stationary law on {0..3, no-state} of a one-closed-class table (exact zeros off the closed class)"""
    c = list(recurrent_classes([list(x) for x in succ])[0]); k = len(c)
    P = np.zeros((4, 4))
    for s in range(4):
        for u in succ[s]:
            P[s, u] += 0.5
    Pc = P[np.ix_(c, c)]
    pc = np.linalg.solve(np.vstack([(Pc.T - np.eye(k))[:-1], np.ones((1, k))]), np.r_[np.zeros(k - 1), 1.0])
    pi = np.zeros(5); pi[c] = pc
    return pi


def two_class(succ):
    return len(recurrent_classes(succ)) > 1


def table_objects(succ, alpha, b_sig=B_SIG):
    P = np.zeros((5, 5))
    for s in range(4):
        for u in succ[s]:
            P[s, u] += 0.5
    P[4, :4] = 0.25                                  # "no state yet": first signal token uniform
    Q = alpha * P + (1 - alpha) * np.eye(5)          # state-before -> state-after (= state-before next token)
    # stationary law (unique closed class assumed)
    pi = stationary(succ)                            # alpha-free: pi Q = pi  <=>  pi P = pi
    b = bias(alpha) if b_sig == B_SIG else np.array([b_sig] * 4 + [(1 - alpha) * (1 + 4 * b_sig) / (4 * alpha)] * 4)
    mu = np.r_[alpha * pi[:4], np.full(4, (1 - alpha) / 4)]           # token marginals (8)
    r = mu / (mu + b)
    g = np.r_[mu[:4], np.zeros(4)]
    rt = r - mu @ r; gt = g - mu @ g                                  # centred at stationary means

    def Mphi(phi):        # (s, s'): E[phi(x); state-after = s' | state-before = s]
        M = alpha * P * np.r_[phi[:4], 0.0][None, :]
        M = M + (1 - alpha) * np.eye(5) * phi[4:].mean()
        return M
    Pi = np.outer(np.ones(5), pi)
    Amat = Q - Pi
    nu0 = np.eye(5)[4]
    return dict(P=P, Q=Q, pi=pi, mu=mu, r=r, g=g, rt=rt, gt=gt, Mg=Mphi(gt), Mr=Mphi(rt),
                er=Mphi(rt).sum(1), eg=Mphi(gt).sum(1), erg=Mphi(rt * gt).sum(1),
                Pi=Pi, A=Amat, nu0=nu0, delta=nu0 - pi, Z=np.linalg.inv(np.eye(5) - Amat))


def constants(succ, alpha, b_sig=B_SIG):
    o = table_objects(succ, alpha, b_sig)
    pi, Mg, Mr, er, eg, erg, A, Z, d = o['pi'], o['Mg'], o['Mr'], o['er'], o['eg'], o['erg'], o['A'], o['Z'], o['delta']
    I = np.eye(5)
    Gam = pi @ Mg @ Z @ er                     # sum_{l>=1} Cov(r(x_t), g(x_{t-l}))      (key holds r, its past holds g)
    Gamp = pi @ Mr @ Z @ eg                    # sum_{l>=1} Cov(r(x_t), g(x_{t+l}))      (future g)
    gam0 = pi @ erg                            # Cov(r(x_t), g(x_t))                     (same token)
    R = [np.linalg.inv(I - z * A) for z in GL_X]
    Hgam = sum(w * (pi @ Mg @ Z @ A @ Rz @ er) for w, Rz in zip(GL_W, R))      # sum_l gamma_l H_{l-1}
    Burn0 = o['nu0'] @ erg                     # key 0 sees itself: E[r~(x0) g~(x0)]
    Burn1 = sum(w * (d @ Rz @ Mg @ Rz @ er) for w, Rz in zip(GL_W, R))        # non-stationary start, keys j>=1
    beta = Burn0 + Burn1 - Hgam - gam0 - Gam - Gamp
    return dict(Gam=Gam, Gamp=Gamp, gam0=gam0, Hgam=Hgam, Burn0=Burn0, Burn1=Burn1, beta=beta)


def avg_weights(T, TS=None):
    TS = T // 2 if TS is None else TS
    i = np.arange(TS, T)
    H = np.r_[0.0, np.cumsum(1.0 / np.arange(1, T + 1))]
    return np.mean(H[i - 1] / i), np.mean(1.0 / i)          # avg of H_{i-1}/i and of 1/i


def theory_TPc(c, T):
    a, b = avg_weights(T)
    return T * (c['Gam'] * a + c['beta'] * b)


def exact_MF(succ_list, alpha, T, b_sig=B_SIG):
    """exact M_i for i = 1..T-1 for each table (vectorised). Returns (ntab, T) array, M[:, i]."""
    objs = [table_objects(s, alpha, b_sig) for s in succ_list]
    n = len(objs)
    Q = np.stack([o['Q'] for o in objs]); Mg = np.stack([o['Mg'] for o in objs]); Mr = np.stack([o['Mr'] for o in objs])
    er = np.stack([o['er'] for o in objs]); eg = np.stack([o['eg'] for o in objs])
    Mrg = []
    for o in objs:
        # E[r(x) g(x); s'|s] -- product function on the same token
        P, a = o['P'], alpha
        M = a * o['P'] * np.r_[(o['rt'] * o['gt'])[:4], 0.0][None, :] + (1 - a) * np.eye(5) * (o['rt'] * o['gt'])[4:].mean()
        Mrg.append(M)
    Mrg = np.stack(Mrg)
    erg = Mrg.sum(2)
    # g~ of the first token for the key-0 label
    H = np.r_[0.0, np.cumsum(1.0 / np.arange(1, T + 1))]
    p = np.zeros((n, 5)); p[:, 4] = 1.0
    u = np.zeros((n, 5))          # E[sum_{k<j} g_k ; s]  (state before j)
    # additive functionals for Term2: R_t = sum_{m<t} r_m, Gs_t = sum_{k<t} g_k, W_t = sum_{k<t} H_k g_k, g0
    ER = np.zeros((n, 5)); EG = np.zeros((n, 5)); EW = np.zeros((n, 5)); E0 = np.zeros((n, 5))
    ERG = np.zeros((n, 5)); ERW = np.zeros((n, 5)); ER0 = np.zeros((n, 5))
    term1 = 0.0 * np.zeros(n)     # running sum_j E[r~_j G~_j]
    M = np.zeros((n, T))
    mv = lambda v, A: np.einsum('ns,nst->nt', v, A)
    for t in range(T):
        if t >= 1:
            i = t
            # Term1 = (1/i) sum_{j<i} E[r_j G_j];  Term2 = (1/i^2) E[R_i (g0 + H_{i-1} Gs_i - W_i)]
            T2 = (ER0.sum(1) + H[i - 1] * ERG.sum(1) - ERW.sum(1)) / i ** 2
            M[:, i] = term1 / i - T2
        # contribution of key j = t to Term1
        if t == 0:
            term1 += np.einsum('ns,ns->n', p, erg)
        else:
            term1 += np.einsum('ns,ns->n', u, er) / t
        # update additive functionals with token t (state-before distribution p)
        gH = H[t]
        nERG = mv(ERG, Q) + mv(ER, Mg) + mv(EG, Mr) + mv(p, Mrg)
        nERW = mv(ERW, Q) + gH * mv(ER, Mg) + mv(EW, Mr) + gH * mv(p, Mrg)
        if t == 0:
            nER0 = mv(p, Mrg); nE0 = mv(p, Mg)
        else:
            nER0 = mv(ER0, Q) + mv(E0, Mr); nE0 = mv(E0, Q)
        nER = mv(ER, Q) + mv(p, Mr); nEG = mv(EG, Q) + mv(p, Mg); nEW = mv(EW, Q) + gH * mv(p, Mg)
        nu = mv(u, Q) + mv(p, Mg)
        ERG, ERW, ER0, E0, ER, EG, EW, u = nERG, nERW, nER0, nE0, nER, nEG, nEW, nu
        p = mv(p, Q)
    return M


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'demo'
    if mode == 'demo':
        succ = [[1, 2], [0, 3], [2, 3], [0, 1]]
        for alpha in (0.6, 1.0):
            c = constants(succ, alpha)
            print(alpha, {k: round(float(v), 6) for k, v in c.items()})
            M = exact_MF([succ], alpha, 4001)[0]
            for i in (100, 1000, 4000):
                print('  i', i, 'i*M_i exact', i * M[i], ' asym', c['Gam'] * (H := sum(1.0 / np.arange(1, i))) + c['beta'])


# ---------------------------------------------------------------- vectorised over tables, any token function r
def batch_objects(succ_list, alpha, b_sig=B_SIG):
    n = len(succ_list)
    P = np.zeros((n, 5, 5))
    for m, succ in enumerate(succ_list):
        for s in range(4):
            for u in succ[s]:
                P[m, s, u] += 0.5
    P[:, 4, :4] = 0.25
    Q = alpha * P + (1 - alpha) * np.eye(5)
    pi = np.stack([stationary(s) for s in succ_list])
    bN = 1e-9 if alpha >= 1 else (1 - alpha) * (1 + 4 * b_sig) / (4 * alpha)
    b = np.r_[[b_sig] * 4, [bN] * 4]
    mu = np.concatenate([alpha * pi[:, :4], np.full((n, 4), (1 - alpha) / 4)], 1)
    g = np.concatenate([mu[:, :4], np.zeros((n, 4))], 1)
    gt = g - (mu * g).sum(1, keepdims=True)
    Pi = pi[:, None, :] * np.ones((1, 5, 1))
    Am = Q - Pi
    Z = np.linalg.inv(np.eye(5) - Am)
    Rz = np.linalg.inv(np.eye(5)[None, None] - GL_X[:, None, None, None] * Am[None])      # (nz, n, 5, 5)
    delta = np.eye(5)[4][None] - pi
    return dict(n=n, P=P, Q=Q, pi=pi, mu=mu, b=b, g=g, gt=gt, A=Am, Z=Z, Rz=Rz, delta=delta, alpha=alpha)


def _Mphi(o, phi):              # phi: (n, 8) -> (n, 5, 5)
    a = o['alpha']
    sig = np.concatenate([phi[:, :4], np.zeros((o['n'], 1))], 1)
    return a * o['P'] * sig[:, None, :] + (1 - a) * np.eye(5)[None] * phi[:, 4:].mean(1)[:, None, None]


def beta_functional(o, r):
    """the linear functionals Gam[r], beta[r] (and pieces) for token function r: (n, 8)"""
    rt = r - (o['mu'] * r).sum(1, keepdims=True)
    gt = o['gt']
    Mg, Mr = _Mphi(o, gt), _Mphi(o, rt)
    er, eg, erg = Mr.sum(2), Mg.sum(2), _Mphi(o, rt * gt).sum(2)
    pi, Z, A, Rz, d = o['pi'], o['Z'], o['A'], o['Rz'], o['delta']
    v = lambda x, M: np.einsum('ns,nst->nt', x, M)
    dot = lambda x, y: np.einsum('ns,ns->n', x, y)
    piMg = v(pi, Mg)
    Gam = dot(v(piMg, Z), er)
    Gamp = dot(v(v(pi, Mr), Z), eg)
    gam0 = dot(pi, erg)
    piMgZA = v(v(piMg, Z), A)
    Hgam = sum(w * dot(v(piMgZA, R), er) for w, R in zip(GL_W, Rz))
    Burn0 = erg[:, 4]
    Burn1 = sum(w * dot(v(v(d, R), Mg), np.einsum('nst,nt->ns', R, er)) for w, R in zip(GL_W, Rz))
    beta = Burn0 + Burn1 - Hgam - gam0 - Gam - Gamp
    return dict(Gam=Gam, Gamp=Gamp, gam0=gam0, Hgam=Hgam, Burn0=Burn0, Burn1=Burn1, beta=beta)


def mechanisms(o, b_sig=B_SIG):
    """split r = mu/(mu+b) = r_N + (1-r_N) sigma - tau - eps_R   (exact, linear)"""
    mu, b, n = o['mu'], o['b'], o['n']
    r = mu / (mu + b)
    rN = r[:, 4]
    sigma = np.r_[np.ones(4), np.zeros(4)][None].repeat(n, 0)
    trans = (o['pi'][:, :4] == 0)
    tau = np.concatenate([trans.astype(float), np.zeros((n, 4))], 1)
    epsR = np.concatenate([np.where(trans, 0.0, 1 - r[:, :4]), np.zeros((n, 4))], 1)
    out = {'M1_transient': beta_functional(o, -tau),
           'M2_displacement': beta_functional(o, (1 - rN)[:, None] * sigma),
           'M3_bias': beta_functional(o, -epsR),
           'total': beta_functional(o, r)}
    return out
