"""
E36 finT v2 -- same Laplace + Feynman-Kac device as e36_finT_core (v1), with a RICHER CHAIN:
    c_j = (sp, s, D)   sp = token of the signal BEFORE the last signal (4 = none: the last signal is x_0)
so the leading term of every mark, e^{-pg} e_{sp}, is now tied to the actual path (v1 drew it independently: A1),
and the query's mark shares its sp with the keys (part of A3 removed).  The gap g and older history stay marks.
"""
import math, os, sys, time
import numpy as np
import numba as nb
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e36_finT_core import (shapes, bvec, succ_of, _merge, TC_EDGES, tc_of, coarse, lam_D, r_atoms, kmeans_w,  # noqa
                           NAMES)

NSP = 5


def mark_law2(succ, alpha, p, tmax, cu, cv, pmin=1e-15, amax=3000):
    """atoms of the joint law of (x_t = s signal, sp = previous signal token, mark).  arrays: s, sp, prob, U, V, dU, dV"""
    eye = np.eye(4)
    gmax = 1 if alpha >= 1 else int(min(tmax, math.ceil(math.log(1e-13) / math.log(1 - alpha)) + 1))
    eg = np.exp(-p * np.arange(gmax + 2))
    cg = np.array([np.exp(-p * np.arange(1, g)).sum() for g in range(gmax + 2)])
    cgp = np.array([(-np.arange(1, g) * np.exp(-p * np.arange(1, g))).sum() for g in range(gmax + 2)])
    z4 = np.zeros((4, 4))
    M = [(np.arange(4) + 4 * 4, np.full(4, 0.25), z4.copy(), np.zeros(4), z4.copy(), np.zeros(4))]  # cs = sp*4+s
    for t in range(1, tmax + 1):
        parts = []
        for g in range(1, min(t, gmax) + 1):
            w = alpha * (1 - alpha) ** (g - 1) * 0.5
            cs0, pr, U0, V0, dU0, dV0 = M[t - g]
            s0 = cs0 % 4
            for c in (0, 1):
                s1 = succ[s0, c]
                U = eg[g] * (eye[s0] + U0); V = cg[g] + eg[g] * V0
                dU = -g * U + eg[g] * dU0; dV = cgp[g] - g * eg[g] * V0 + eg[g] * dV0
                parts.append((s0 * 4 + s1, pr * w, U, V, dU, dV))
        cat = [np.concatenate([q[k] for q in parts]) for k in range(6)]
        keep = cat[1] > pmin
        cat = [c[keep] for c in cat]
        mm = _merge(*cat, cu, cv)
        while len(mm[1]) > amax:
            cu *= 1.5; cv *= 1.5
            mm = _merge(*mm, cu, cv)
        M.append(mm)
    return M


def class_laws2(M, tmax, A, cu, cv):
    ntc = len(TC_EDGES); laws = {}
    for k in range(ntc):
        lo = TC_EDGES[k]; hi = min((TC_EDGES[k + 1] - 1) if k + 1 < ntc else tmax, tmax)
        for cs in range(NSP * 4):
            acc = []
            for t in range(lo, hi + 1):
                css, pr, U, V, dU, dV = M[t]
                m = css == cs; tot = pr[m].sum()
                if tot <= 0:
                    continue
                acc.append((pr[m] / tot, U[m], V[m], dU[m], dV[m]))
            if not acc:
                laws[k, cs] = None; continue
            cat = [np.concatenate([a[q] for a in acc]) for q in range(5)]; cat[0] = cat[0] / len(acc)
            laws[k, cs] = coarse(*cat, A, cu, cv)
    return laws


@nb.njit(cache=True)
def _factors2(lam, uq, aq, sig, rq, dpq, daq, a2, b2, c2, sref, ybq, bq, R, DRP, DRA, PR, succ, val, dual, kap):
    NTC, NS, ND, A, _ = R.shape
    L = lam.shape[0]
    ds = np.empty(5)
    for tc in range(NTC):
        for cs in range(NS):
            s = cs % 4
            for dc in range(ND):
                for a in range(A):
                    pr = PR[tc, cs, dc, a]
                    if pr == 0.0:
                        continue
                    sc = 0.0; ra = 0.0; dpa = 0.0; daa = 0.0; ov = 0.0; dp1 = 0.0; da1 = 0.0
                    for z in range(4):
                        rz = R[tc, cs, dc, a, z]
                        sc += uq[z] * rz; ov += rq[z] * rz
                        dp1 += dpq[z] * rz + rq[z] * DRP[tc, cs, dc, a, z]
                        da1 += daq[z] * rz + rq[z] * DRA[tc, cs, dc, a, z]
                    if sig:
                        ra = R[tc, cs, dc, a, aq]; dpa = DRP[tc, cs, dc, a, aq]; daa = DRA[tc, cs, dc, a, aq]
                    ds[0] = b2 * dpa + c2 * dp1 - kap[0]; ds[1] = b2 * daa + c2 * da1 - kap[1]
                    ds[3] = ra - kap[3]; ds[4] = ov - kap[4]
                    for x in range(3):
                        nu = 1.0 if x == 2 else 0.0
                        w = math.exp(a2 * nu + sc - sref)
                        ds[2] = nu - kap[2]
                        tok = succ[s, x] if x < 2 else 4
                        for q in range(4):
                            yb = ybq[q]
                            if yb < 0:
                                m0 = 1.0; p0 = 1.0; m1 = 0.0; p1 = 0.0
                            else:
                                bb = bq[q]
                                if x < 2:
                                    m0 = (1.0 if tok == yb else 0.0) + bb; p0 = 1.0; m1 = 0.0; p1 = 0.0
                                elif yb == 4:
                                    m0 = 1.0 + bb; p0 = 0.25; m1 = bb; p1 = 0.75
                                else:
                                    m0 = bb; p0 = 1.0; m1 = 0.0; p1 = 0.0
                            for l in range(L):
                                e0 = math.exp(-lam[l] * w * m0)
                                v = p0 * e0; g = p0 * w * m0 * e0
                                if p1 > 0.0:
                                    e1 = math.exp(-lam[l] * w * m1)
                                    v += p1 * e1; g += p1 * w * m1 * e1
                                val[q, l, tc, cs, dc, x] += pr * v
                                for k in range(5):
                                    dual[q, l, k, tc, cs, dc, x] += pr * g * ds[k]


@nb.njit(cache=True)
def _fk2(lam, hw, hwg, val, dual, val0, dual0, tcmap, dmap, succ, alpha, G, T, ilo, s1, qw, out):
    """chain state (cs = sp*4+s, D).  out[q, i, 0..5] accumulated over lambda."""
    L = lam.shape[0]
    NS = 4 * NSP
    for q in range(4):
        for l in range(L):
            F = np.zeros((NS, G + 1)); Gd = np.zeros((5, NS, G + 1))
            for s in range(4):
                F[16 + s, 1] = 0.25 * val0[q, l, s]
                for k in range(5):
                    Gd[k, 16 + s, 1] = 0.25 * dual0[q, l, k, s]
            for i in range(1, T):
                if i >= ilo:
                    for sp in range(NSP):
                        cs = sp * 4 + s1
                        for D in range(1, min(i, G) + 1):
                            wq = qw[q, i, cs, D]
                            if wq == 0.0:
                                continue
                            out[q, i, 0] -= hw[l] * F[cs, D] * wq
                            for k in range(5):
                                out[q, i, 1 + k] += hwg[l] * lam[l] * Gd[k, cs, D] * wq
                if i == T - 1:
                    break
                Fn = np.zeros((NS, G + 1)); Gn = np.zeros((5, NS, G + 1))
                for cs in range(NS):
                    s = cs % 4
                    for D in range(1, min(i, G) + 1):
                        f = F[cs, D]
                        if f == 0.0:
                            continue
                        tc = tcmap[i - D]; dc = dmap[D]
                        for c in range(2):
                            cs2 = s * 4 + succ[s, c]
                            v = val[q, l, tc, cs, dc, c]; pr = 0.5 * alpha
                            Fn[cs2, 1] += pr * f * v
                            for k in range(5):
                                Gn[k, cs2, 1] += pr * (Gd[k, cs, D] * v + f * dual[q, l, k, tc, cs, dc, c])
                        if alpha < 1.0:
                            Dn = D + 1 if D < G else G
                            v = val[q, l, tc, cs, dc, 2]; pr = 1.0 - alpha
                            Fn[cs, Dn] += pr * f * v
                            for k in range(5):
                                Gn[k, cs, Dn] += pr * (Gd[k, cs, D] * v + f * dual[q, l, k, tc, cs, dc, 2])
                F = Fn; Gd = Gn


@nb.njit(cache=True)
def _fk2store(lam, val, dual, val0, dual0, tcmap, dmap, succ, alpha, G, T, ilo, s1, out):
    """same recursion, stores F and Gd at every (q, l, i >= ilo, cs with s = s1, D): out[q,l,i,sp,D,0..5]"""
    L = lam.shape[0]
    NS = 4 * NSP
    for q in range(4):
        for l in range(L):
            F = np.zeros((NS, G + 1)); Gd = np.zeros((5, NS, G + 1))
            for s in range(4):
                F[16 + s, 1] = 0.25 * val0[q, l, s]
                for k in range(5):
                    Gd[k, 16 + s, 1] = 0.25 * dual0[q, l, k, s]
            for i in range(1, T):
                if i >= ilo:
                    for sp in range(NSP):
                        cs = sp * 4 + s1
                        for D in range(1, min(i, G) + 1):
                            out[q, l, i, sp, D, 0] = F[cs, D]
                            for k in range(5):
                                out[q, l, i, sp, D, 1 + k] = Gd[k, cs, D]
                if i == T - 1:
                    break
                Fn = np.zeros((NS, G + 1)); Gn = np.zeros((5, NS, G + 1))
                for cs in range(NS):
                    s = cs % 4
                    for D in range(1, min(i, G) + 1):
                        f = F[cs, D]
                        if f == 0.0:
                            continue
                        tc = tcmap[i - D]; dc = dmap[D]
                        for c in range(2):
                            cs2 = s * 4 + succ[s, c]
                            v = val[q, l, tc, cs, dc, c]; pr = 0.5 * alpha
                            Fn[cs2, 1] += pr * f * v
                            for k in range(5):
                                Gn[k, cs2, 1] += pr * (Gd[k, cs, D] * v + f * dual[q, l, k, tc, cs, dc, c])
                        if alpha < 1.0:
                            Dn = D + 1 if D < G else G
                            v = val[q, l, tc, cs, dc, 2]; pr = 1.0 - alpha
                            Fn[cs, Dn] += pr * f * v
                            for k in range(5):
                                Gn[k, cs, Dn] += pr * (Gd[k, cs, D] * v + f * dual[q, l, k, tc, cs, dc, 2])
                F = Fn; Gd = Gn


def kappa2(R, DRP, DRA, PR, uq, aq, sig, rq, dpq, daq, a2, b2, c2, sref, alpha):
    k = R.shape[0] - 1
    r = R[k, :, 0]; dr = DRP[k, :, 0]; da = DRA[k, :, 0]; pr = PR[k, :, 0]
    sc = r @ uq; num = np.zeros(5); den = 0.0
    for px, nu in [(alpha, 0.0), (1 - alpha, 1.0)]:
        if px <= 0:
            continue
        w = px * pr * np.exp(a2 * nu + sc - sref)
        ds = np.stack([(b2 * dr[..., aq] if sig else 0 * sc) + c2 * (r @ dpq + dr @ rq),
                       (b2 * da[..., aq] if sig else 0 * sc) + c2 * (r @ daq + da @ rq),
                       np.full_like(sc, nu), (r[..., aq] if sig else 0 * sc), r @ rq], -1)
        num += (w[..., None] * ds).reshape(-1, 5).sum(0); den += w.sum()
    return num / den if den > 0 else np.zeros(5)


def table_gT2(tab, theta, alpha, T, opts=None):
    o = dict(ilo=None, cu=None, A=24, K=8, h=1.0, tcap=100, eps_score=0.01, tlo=10.0, thi=4.0, lz=1e-6, lb=1e6, mode='full', gcut=1e-8, qweight=0.0)
    if opts:
        o.update(opts)
    p, a1, a2, b2, c2 = [float(v) for v in theta]
    succ = succ_of(tab); bs, bn = bvec(alpha)
    ilo = T // 2 if o['ilo'] is None else o['ilo']
    scale = abs(b2) + abs(c2) + 1e-3
    cu = o['cu'] if o['cu'] else max(1e-4, min(0.05, o['eps_score'] / scale)); cv = cu / max(math.exp(a1), 1e-12)
    tmax = min(T, o['tcap'])
    G = 1 if alpha >= 1 else min(T, int(math.ceil(math.log(o['gcut']) / math.log(1 - alpha))) + 1)
    logl, rho = lam_D(p, a1, max(G, 2))
    dmap = np.zeros(G + 1, np.int64); dreps = [(-np.inf, 0.0, False)]
    for D in range(1, G + 1):
        if logl[D] < math.log(o['lz']):
            dmap[D] = 0
        elif logl[D] > math.log(o['lb']):
            if not any(z for _, _, z in dreps):
                dreps.append((np.inf, 0.0, True))
            dmap[D] = [k for k, d in enumerate(dreps) if d[2]][0]
        else:
            dreps.append((logl[D], rho[D], False)); dmap[D] = len(dreps) - 1
    ND = len(dreps); NS = 4 * NSP
    M = mark_law2(succ, alpha, p, tmax, cu, cv)
    laws = class_laws2(M, tmax, o['A'], cu, cv)
    NTC = len(TC_EDGES); A = o['A']
    R = np.zeros((NTC, NS, ND, A, 4)); DRP = np.zeros_like(R); DRA = np.zeros_like(R); PR = np.zeros((NTC, NS, ND, A))
    for (k, cs), law in laws.items():
        if law is None:
            continue
        pr, U, V, dU, dV = law; n = len(pr)
        for dc, (lg, rh, zero) in enumerate(dreps):
            if zero:
                PR[k, cs, dc, 0] = 1.0; continue
            r, dp_, da_ = r_atoms(cs % 4, U, V, dU, dV, lg, rh, a1)
            R[k, cs, dc, :n] = r; DRP[k, cs, dc, :n] = dp_; DRA[k, cs, dc, :n] = da_; PR[k, cs, dc, :n] = pr
    tcmap = np.array([tc_of(t) for t in range(T + 1)], np.int64)
    if o['mode'] == 'both':
        r1 = _table_core(o | dict(mode='full'), T, alpha, succ, bs, bn, ilo, a2, b2, c2, G, dmap, ND, NS, NTC, A, R, DRP, DRA, PR, tcmap)
        r2 = _table_core(o | dict(mode='M1'), T, alpha, succ, bs, bn, ilo, a2, b2, c2, G, dmap, ND, NS, NTC, A, R, DRP, DRA, PR, tcmap)
        return dict(g=r1[0], loss=r1[1], g_M1=r2[0], loss_M1=r2[1], G=G, ND=ND)
    g_out, l_out = _table_core(o, T, alpha, succ, bs, bn, ilo, a2, b2, c2, G, dmap, ND, NS, NTC, A, R, DRP, DRA, PR, tcmap)
    return dict(g=g_out, loss=l_out, G=G, ND=ND)


def _table_core(o, T, alpha, succ, bs, bn, ilo, a2, b2, c2, G, dmap, ND, NS, NTC, A, R, DRP, DRA, PR, tcmap):
    g_out = np.zeros((T, 5)); l_out = np.zeros(T)
    for s1 in range(4):
        css = [sp * 4 + s1 for sp in range(NSP)]
        m = PR[:, css] > 0
        if not m.any():
            continue
        X = R[:, css][m]; W = PR[:, css][m]
        if o['qweight'] > 0:      # weight atoms by how often such a query occurs (D-class and time-class frequency)
            pdc = np.zeros(ND)
            for D in range(1, G + 1):
                pdc[dmap[D]] += (1.0 if alpha >= 1 else alpha * (1 - alpha) ** (D - 1))
            ntc = np.array([max(1, min(TC_EDGES[k + 1] if k + 1 < NTC else T, T) - TC_EDGES[k]) for k in range(NTC)], float)
            fw = (ntc[:, None, None, None] * pdc[None, None, :, None]) * np.ones(PR[:, css].shape)
            W = W * fw[m] ** o['qweight']
        lab, Cc = kmeans_w(X, W, o['K'])
        assign = -np.ones((NTC, NSP, ND, A), np.int64); assign[m] = lab
        for kk in range(len(Cc)):
            mk = lab == kk; ww = W[mk] / W[mk].sum()
            rq = (ww[:, None] * X[mk]).sum(0)
            dpq = (ww[:, None] * DRP[:, css][m][mk]).sum(0); daq = (ww[:, None] * DRA[:, css][m][mk]).sum(0)
            pk = np.zeros((NTC, NSP, ND))
            for tc in range(NTC):
                for sp in range(NSP):
                    for dc in range(ND):
                        pk[tc, sp, dc] = PR[tc, sp * 4 + s1, dc][assign[tc, sp, dc] == kk].sum()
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
                wmin = math.exp(min(a2, 0.0) + float(sc_all[PR > 0].min()) - sref)
                ylb = min(bs, bn if alpha < 1 else bs) * wmin
                tau = np.arange(-math.log(T) - o['tlo'], -math.log(ylb) + o['thi'] + o['h'], o['h'])
                lam = np.exp(tau); nt = len(tau)
                if o['mode'] == 'M1':
                    eps = 1e-7 / T
                    lam = np.array([0.0, eps]); nt = 2
                hw = np.full(nt, o['h']); hw[0] = hw[-1] = o['h'] / 2
                hwg = hw.copy(); hwg[0] += 1.0
                val = np.zeros((4, nt, NTC, NS, ND, 3)); dual = np.zeros((4, nt, 5, NTC, NS, ND, 3))
                kap = kappa2(R, DRP, DRA, PR, uq, aq, sig, rq, dpq, daq, a2, b2, c2, sref, alpha)
                _factors2(lam, uq, aq, sig, rq, dpq, daq, a2, b2, c2, sref, ybq, bq, R, DRP, DRA, PR, succ, val, dual, kap)
                val0 = np.zeros((4, nt, 4)); dual0 = np.zeros((4, nt, 5, 4))
                for s in range(4):
                    w0 = math.exp(uq[s] - sref)
                    ds = np.array([c2 * dpq[s], c2 * daq[s], 0.0, 1.0 if (sig and s == aq) else 0.0, rq[s]]) - kap
                    for q in range(4):
                        m0 = 1.0 if ybq[q] < 0 else (1.0 if s == ybq[q] else 0.0) + bq[q]
                        e0 = np.exp(-lam * w0 * m0)
                        val0[q, :, s] = e0; dual0[q, :, :, s] = (w0 * m0 * e0)[:, None] * ds[None, :]
                qw = np.zeros((4, T, NS, G + 1))
                for i in range(ilo, T):
                    for D in range(1, min(i, G) + 1):
                        for sp in range(NSP):
                            qw[:, i, sp * 4 + s1, D] = pk[tcmap[i - D], sp, dmap[D]] * px * py
                if o['mode'] == 'M1':
                    st = np.zeros((4, 2, T, NSP, G + 1, 6))
                    _fk2store(lam, val, dual, val0, dual0, tcmap, dmap, succ, float(alpha), G, T, ilo, s1, st)
                    P0 = st[:, 0, :, :, :, 0]                                   # (4,T,NSP,G+1) = P(c)
                    mY = (st[:, 0, :, :, :, 0] - st[:, 1, :, :, :, 0]) / eps     # E[Y 1c]
                    mX = st[:, 0, :, :, :, 1:]                                  # E[X 1c]
                    ok = (P0 > 0) & (mY > 0)
                    ratio = np.where(ok[..., None], mX / np.where(ok, mY, 1)[..., None], 0.0)
                    lr = np.where(ok, np.log(np.where(ok, mY, 1) / np.where(ok, P0, 1)), 0.0)
                    qq = qw[:, :, [sp * 4 + s1 for sp in range(NSP)], :]       # (4,T,NSP,G+1)
                    wgt = qq * P0
                    gq = (wgt[..., None] * ratio).sum((2, 3))                    # (4,T,5)
                    lq = (wgt * lr).sum((2, 3))
                    g_out += gq[0] - gq[1:].sum(0); l_out += lq[0] - lq[1:].sum(0)
                else:
                    out = np.zeros((4, T, 7))
                    _fk2(lam, hw, hwg, val, dual, val0, dual0, tcmap, dmap, succ, float(alpha), G, T, ilo, s1, qw, out)
                    g_out += out[0, :, 1:6] - out[1:, :, 1:6].sum(0)
                    l_out += out[0, :, 0] - out[1:, :, 0].sum(0)
    l_out[ilo:] += math.log(1 + 4 * bs + 4 * bn)
    return g_out, l_out


def _work2(args):
    o, theta, alpha, T, opts = args
    reps, _, _ = shapes(); t0 = time.time()
    r = table_gT2(reps[o], theta, alpha, T, opts); r['sec'] = time.time() - t0
    return o, r


def gT2(theta, alpha, T, opts=None, nproc=None):
    reps, counts, _ = shapes()
    nproc = nproc or int(os.environ.get('FINT_NPROC', '4'))
    import multiprocessing as mp
    res = {}
    with mp.get_context('fork').Pool(nproc) as pool:
        for o, r in pool.imap_unordered(_work2, [(o, list(theta), alpha, T, opts) for o in range(len(reps))]):
            res[o] = r
    return res, counts
