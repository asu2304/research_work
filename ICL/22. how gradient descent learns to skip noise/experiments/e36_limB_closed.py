"""
E36 limB -- closed forms of G_inf in limiting regimes.

(i)  PERFECT LAYER 1 (p -> inf, a1 -> -inf: rho_j = e_{s(j)}, s(j) = last signal before j).
     zeta = alpha / (alpha + (1-alpha) e^{a2})       (signal share of layer-2 attention; same for every query)
     group weights over key states s':  omega_{s'} = pi_{s'} exp(b2 1[s'=x_q] + c2 1[s'=s])  (b2 term only if x_q signal)
     m = sum_{s'} omega_{s'} P(s',.) / sum omega      (mixture of successor rows), F[y] = zeta m_y (signal),
     (1-zeta)/4 (each noise token).
     L = (1-alpha)(-log((1-zeta)/4 + b_n)) + alpha E_q[-log(zeta m_q[y] + b)] + log(1+4b+4b_n)
     G_a2 = zeta(1-zeta)[ alpha E_q E_y m_y/(zeta m_y + b) - (1-alpha)/(1-zeta+4 b_n) ]
     G_b2 = -alpha^2 E_{s,v,y}[ zeta W_v (P(v,y) - m_y)/(zeta m_y + b) ]                    (post-signal queries)
     G_c2 = -alpha(1-alpha) E_{s,y}[ zeta W_s (P(s,y) - m_y)/(zeta m_y + b) ]  (post-noise, x_q noise)
            -alpha^2 E_{s,v,y}[ zeta W_s (P(s,y) - m_y)/(zeta m_y + b) ]                   (post-signal)
     W_t = omega_t / sum omega (posterior group weight). G_p = G_a1 = 0.
(ii) FIRST CORRECTIONS ("two-signal + cliff" model): rho = (e_{s1} + lambda 1[adj] e_{s2}) / (kappa_{d1} + (1-eta)(1 + lambda 1[adj])),
     adj = the position before s1's is signal (prob alpha), s2 ~ Q(s1,.), kappa_d = eta e^{p(d-1)}/(1-lambda).
     Exact to O(lambda^2) in the recency leak and exact in the noise leak (cliff) of the most recent signal.
(iii) a1 = 0: rho = (1-lambda) sum_m lambda^{d_m-1} e_{s_m} is LINEAR in the past -> the key-side generating function
     K(u)[y] = E_k[e^{<u,rho_k>} 1[x_k=y]] is a product over past signals: exact transfer-operator recursion
     V_l(s) = (1-alpha) V_{l+1}(s) + alpha sum_s' Q(s,s') e^{(1-lambda) lambda^{l-1} u_{s'}} V_{l+1}(s'),  V_inf = 1.
"""
import math, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e36_limB_engine as E

DT = torch.float64


# ------------------------------------------------------------------------------------------- (i) perfect
def perfect_class(theta, alpha, P, cls, pi):
    """explicit closed form (numpy) for one class: returns L (without the constant) and G (5,)"""
    p, a1, a2, b2, c2 = theta
    bs, bn = E.bias_vec(alpha)
    zeta = alpha / (alpha + (1 - alpha) * math.exp(a2))
    L = (1 - alpha) * -math.log((1 - zeta) / 4 + bn) if alpha < 1 else 0.0
    Ga2_sig = 0.0; Gb2 = 0.0; Gc2 = 0.0; Lsig = 0.0
    C = list(cls)
    # post-noise queries (x_q noise, state s): weight (1-alpha) pi_s, targets y ~ P(s,.)
    if alpha < 1:
        for s in C:
            om = pi.copy(); om[s] *= math.exp(c2)
            W = om / om.sum(); m = W @ P
            for y in C:
                if P[s, y] == 0:
                    continue
                q = (1 - alpha) * pi[s] * P[s, y]
                den = zeta * m[y] + bs
                Lsig += q * -math.log(den)
                Ga2_sig += q * m[y] / den
                Gc2 += -q * zeta * W[s] * (P[s, y] - m[y]) / den
    # post-signal queries (state s, x_q = v): weight alpha pi_s P(s,v), targets y ~ P(v,.)
    for s in C:
        for v in C:
            if P[s, v] == 0:
                continue
            om = pi.copy(); om[v] *= math.exp(b2); om[s] *= math.exp(c2)
            W = om / om.sum(); m = W @ P
            for y in C:
                if P[v, y] == 0:
                    continue
                q = alpha * pi[s] * P[s, v] * P[v, y]
                den = zeta * m[y] + bs
                Lsig += q * -math.log(den)
                Ga2_sig += q * m[y] / den
                Gb2 += -q * zeta * W[v] * (P[v, y] - m[y]) / den
                Gc2 += -q * zeta * W[s] * (P[s, y] - m[y]) / den
    L += alpha * Lsig
    Ga2 = zeta * (1 - zeta) * (alpha * Ga2_sig - ((1 - alpha) / (1 - zeta + 4 * bn) if alpha < 1 else 0.0))
    return L, np.array([0.0, 0.0, Ga2, alpha * Gb2, alpha * Gc2])


def perfect(theta, alpha, per_orbit=False):
    reps, counts = E.shapes()
    bs, bn = E.bias_vec(alpha)
    Ls, Gs = [], []
    for tab in reps:
        P = E.Pmat(tab); L = 0.0; G = np.zeros(5)
        for cls, a_c, pi in E.closed_classes(P):
            l, g = perfect_class(theta, alpha, P, cls, pi)
            L += a_c * l; G += a_c * g
        Ls.append(L); Gs.append(G)
    wt = counts / counts.sum()
    out = dict(L=float(wt @ np.array(Ls) + math.log(1 + 4 * bs + 4 * bn)), G=wt @ np.array(Gs))
    if per_orbit:
        out['G_orbit'] = np.array(Gs)
    return out


# ----------------------------------------------------------------------------- (ii) two-signal + cliff model
def local_ctx(P, pi, cls, p, a1, alpha, order=1, eps_rho=1e-12):
    """contexts of the two-signal + cliff model (order=1) or the cliff-only model (order=0, older signals dropped)."""
    lam, eta = math.exp(-p), math.exp(a1)
    Q = np.zeros((4, 4))
    for s in cls:
        for sp in cls:
            Q[s, sp] = pi[sp] * P[sp, s] / pi[s]
    if alpha >= 1:
        Dmax = 1
    else:
        Dmax = max(1, min(1 + math.ceil((math.log(1 / eps_rho) - a1) / p),
                          1 + math.ceil(math.log(1e-16) / math.log(1 - alpha))))
    d1 = np.arange(1, Dmax + 1)
    pd = alpha * (1 - alpha) ** (d1 - 1.0)
    if alpha < 1:
        pd[-1] = (1 - alpha) ** (Dmax - 1.0)
    kap = np.exp(a1 + p * (d1 - 1) - math.log1p(-lam))
    dkap = kap * ((d1 - 1) - lam / (1 - lam))
    out = dict(s1=[], w=[], rho=[], J=[], rad=[])
    for s1 in cls:
        branches = [(None, 1.0 if order == 0 else 1 - alpha)]
        if order >= 1:
            branches += [(s2, alpha * Q[s1, s2]) for s2 in cls if Q[s1, s2] > 0]
        for s2, wb in branches:
            V = np.zeros(4); V[s1] = 1.0; V1 = np.zeros(4)
            if s2 is not None:
                V[s2] += lam; V1[s2] += lam                 # A = lam e_s2, A1 = 1*lam e_s2 (= -dA/dp)
            nrm = V.sum()
            Den = kap + (1 - eta) * nrm
            rho = V[None, :] / Den[:, None]
            dDp = dkap - (1 - eta) * V1.sum(); dDa = kap - eta * nrm
            Jp = -V1[None, :] / Den[:, None] - rho * (dDp / Den)[:, None]
            Ja = -rho * (dDa / Den)[:, None]
            out['s1'].append(np.full(Dmax, s1)); out['w'].append(pi[s1] * wb * pd); out['rho'].append(rho)
            out['J'].append(np.stack([Jp, Ja], -1)); out['rad'].append(np.zeros(Dmax))
    return {k: np.concatenate(v) for k, v in out.items()}


def perfect_ctx(pi, cls):
    n = len(cls)
    rho = np.zeros((n, 4)); rho[np.arange(n), list(cls)] = 1.0
    return dict(s1=np.array(cls), w=pi[list(cls)], rho=rho, J=np.zeros((n, 4, 2)), rad=np.zeros(n))


def model_G(theta, alpha, which='local', order=1):
    """table-averaged L, G with contexts from a model ('perfect' or 'local'), via the engine's layer-2 code."""
    reps, counts = E.shapes()
    bs, bn = E.bias_vec(alpha)
    th0 = np.asarray(theta, float)
    Ls, Gs = [], []
    for tab in reps:
        P = E.Pmat(tab); L = 0.0; G = np.zeros(5)
        for cls, a_c, pi in E.closed_classes(P):
            ctx = perfect_ctx(pi, cls) if which == 'perfect' else local_ctx(P, pi, cls, th0[0], th0[1], alpha, order)
            th = torch.tensor(th0, dtype=DT, requires_grad=True)
            l, _ = E.class_loss(th, th0, ctx, P, alpha)
            l.backward()
            L += a_c * float(l); G += a_c * th.grad.numpy()
        Ls.append(L); Gs.append(G)
    wt = counts / counts.sum()
    return dict(L=float(wt @ np.array(Ls) + math.log(1 + 4 * bs + 4 * bn)), G=wt @ np.array(Gs))


# ------------------------------------------------------------------------------- (iii) a1 = 0 transfer operator
def keyside_a1zero(U, P, pi, cls, p, alpha, a2, Lmax=None):
    """exact K(u) = E_k[e^{a2 nu_k + <u,rho_k>} e_{x_k}] (signal y 0..3, lumped noise) at a1 = 0 for many u (n,4)."""
    lam = math.exp(-p)
    if Lmax is None:
        Lmax = int(math.ceil(60 / p)) + 5
    Q = np.zeros((4, 4))
    for s in cls:
        for sp in cls:
            Q[s, sp] = pi[sp] * P[sp, s] / pi[s]
    n = len(U)
    V = np.ones((n, 4))                    # V_{l}(s) for l = Lmax+1
    for l in range(Lmax, 0, -1):           # V_l(s): positions at depth >= l, given the newer signal state s
        fac = np.exp((1 - lam) * lam ** (l - 1) * U)          # (n,4) factor if position l holds signal s'
        V = (1 - alpha) * V + alpha * (fac * V) @ Q.T
    # the key's own token: x_k depends on s1 = newest signal before k (depth >= 1). V_1(s) above conditions on a state
    # "newer than depth 1"; we instead need E[... | s1] summed over s1 ~ pi with x_k ~ P(s1,.):
    # E[e^{<u,rho>} 1[s1 = s]] = sum_{d1} alpha (1-alpha)^{d1-1} pi_s e^{(1-lam) lam^{d1-1} u_s} W_{d1+1}(s)
    # where W_l(s) = E[prod over depth >= l | signal at depth l-1 is s] = V_l(s). Recompute with storage.
    Vs = [None] * (Lmax + 2)
    V = np.ones((n, 4)); Vs[Lmax + 1] = V
    for l in range(Lmax, 0, -1):
        fac = np.exp((1 - lam) * lam ** (l - 1) * U)
        V = (1 - alpha) * V + alpha * (fac * V) @ Q.T
        Vs[l] = V
    G = np.zeros((n, 4))
    for d1 in range(1, Lmax + 1):
        pd = alpha * (1 - alpha) ** (d1 - 1) if alpha < 1 else (1.0 if d1 == 1 else 0.0)
        if pd == 0:
            continue
        G += pd * pi[None, :] * np.exp((1 - lam) * lam ** (d1 - 1) * U) * Vs[d1 + 1]
    K = np.concatenate([alpha * G @ P, (1 - alpha) * math.exp(a2) * G.sum(1, keepdims=True)], 1)
    return K


if __name__ == '__main__':
    # quick self-test: explicit closed form vs engine layer-2 code on perfect contexts
    for th, al in [([9, -60, -3, 7, 4], 0.6), ([9, -60, -1, 2, 1], 0.3), ([9, -60, -5, 12, 6], 0.9), ([9, -60, 0, 0, 0], 0.6)]:
        a = perfect(th, al); b = model_G(th, al, 'perfect')
        print(th, al, a['L'], b['L'], a['G'], b['G'], np.abs(a['G'] - b['G']).max())


# ------------------------------------------------------------------- response functions of the perfect point
def _avg_L_ctx(theta, alpha, make_ctx):
    """table-averaged L (no constant) with contexts make_ctx(P, pi, cls); no gradient."""
    reps, counts = E.shapes()
    th0 = np.asarray(theta, float)
    tot = 0.0
    for tab, cnt in zip(reps, counts):
        P = E.Pmat(tab)
        for cls, a_c, pi in E.closed_classes(P):
            th = torch.tensor(th0, dtype=DT)
            l, _ = E.class_loss(th, th0, make_ctx(P, pi, cls), P, alpha)
            tot += cnt / counts.sum() * a_c * float(l)
    return tot


def rec_response(theta, alpha, h=1e-5):
    """R_rec = (1/alpha) dL/d eps at eps=0 for rho = e_{s1} + eps 1[adj](e_{s2} - e_{s1}) (adj w.p. alpha, s2 ~ Q(s1,.)).
    Leading recency term:  G_p^rec = -alpha e^{-p} R_rec + O(e^{-2p})."""
    def mk(eps):
        def f(P, pi, cls):
            Q = np.zeros((4, 4))
            for s in cls:
                for sp in cls:
                    Q[s, sp] = pi[sp] * P[sp, s] / pi[s]
            s1l, wl, rl = [], [], []
            for s1 in cls:
                e1 = np.eye(4)[s1]
                s1l.append(s1); wl.append(pi[s1] * (1 - alpha)); rl.append(e1)
                for s2 in cls:
                    if Q[s1, s2] > 0:
                        s1l.append(s1); wl.append(pi[s1] * alpha * Q[s1, s2]); rl.append(e1 + eps * (np.eye(4)[s2] - e1))
            n = len(wl)
            return dict(s1=np.array(s1l), w=np.array(wl), rho=np.array(rl), J=np.zeros((n, 4, 2)), rad=np.zeros(n))
        return f
    return (_avg_L_ctx(theta, alpha, mk(h)) - _avg_L_ctx(theta, alpha, mk(-h))) / (2 * h) / alpha


def gain_response(theta, alpha, gs, mass=1e-4):
    """Delta L'(g): derivative w.r.t. g of the loss change (per unit context mass) when a fraction `mass` of every
    s1-context has gain g (rho = g e_{s1}) instead of 1; linear response in mass. Returns array over gs.
    Cliff terms:  G_a1 ~ -sum_d alpha(1-alpha)^{d-1} g_d(1-g_d) DL'(g_d),
                  G_p^cliff ~ -sum_d alpha(1-alpha)^{d-1} g_d^2 kappa_d (d-1-lambda/(1-lambda)) DL'(g_d)."""
    out = []
    for g in gs:
        def mk(gg):
            def f(P, pi, cls):
                s1l, wl, rl = [], [], []
                for s1 in cls:
                    e1 = np.eye(4)[s1]
                    s1l += [s1, s1]; wl += [pi[s1] * (1 - mass), pi[s1] * mass]; rl += [e1, gg * e1]
                n = len(wl)
                return dict(s1=np.array(s1l), w=np.array(wl), rho=np.array(rl), J=np.zeros((n, 4, 2)), rad=np.zeros(n))
            return f
        h = 1e-4
        out.append((_avg_L_ctx(theta, alpha, mk(g + h)) - _avg_L_ctx(theta, alpha, mk(g - h))) / (2 * h) / mass)
    return np.array(out)


def first_order(theta, alpha, dmax=400):
    """G_p, G_a1 from the leading corrections: recency (O(e^{-p})) + cliff sum (exact in the gain, linear in mass)."""
    p, a1 = theta[0], theta[1]
    lam, eta = math.exp(-p), math.exp(a1)
    R = rec_response(theta, alpha)
    d = np.arange(1, dmax + 1)
    kap = np.exp(np.minimum(a1 + p * (d - 1) - math.log1p(-lam), 700))
    g = 1 / (1 + kap - eta)
    gk = g * (1 - g * (1 - eta))                       # = g^2 kappa, overflow-safe
    w = alpha * (1 - alpha) ** (d - 1.0)
    sel = (w * g * (1 - g) > 1e-14)
    dL = np.zeros(len(d)); dL[sel] = gain_response(theta, alpha, g[sel])
    Ga1 = -(w * g * (1 - g) * dL).sum()
    Gp_cliff = -(w * g * gk * ((d - 1) - lam / (1 - lam)) * dL).sum()
    return dict(R_rec=R, Gp_rec=-alpha * lam * R, Gp_cliff=Gp_cliff, Ga1=Ga1, Gp=-alpha * lam * R + Gp_cliff,
                dstar=1 + (abs(a1) + math.log(1 - lam)) / p)
