"""
E32 -- certificate that the table-averaged T=100 pull P_b(alpha) > 0 for EVERY alpha in (0, 1].

P_b(alpha) = sum over terms  c * alpha^A (1-alpha)^B psi(alpha)   (e30 notation; psi analytic for |alpha| < 0.35).
(1) Near 0: P_b = sum_m r_m alpha^m. e31 proves EXACTLY r_0..r_4 = 0 (k <= 2 signal keys, rational arithmetic).
    r_5..r_8 computed with a rounding bound; the tail m >= 9 bounded by a majorant series and Cauchy's estimate:
       |sum_{m>8} r_m a^m| <= Rmaj(e) (a/e)^9 / (1 - a/e),  Rmaj(e) = sum |c| e^A (1+e)^B psimaj(e).
    => P_b(a) > 0 on (0, a1].
(2) On [a1, 1]: interval bisection with the second-order bound of e30 (value and derivative at the midpoint,
    a bound on the second derivative, plus a rounding allowance).
"""
import glob, json, math, os, pickle
from fractions import Fraction as Fr
import numpy as np
import e30_certify_all_alpha as E

HERE = os.path.dirname(os.path.abspath(__file__))
C0 = E.C0


def load_average():
    fs = sorted(glob.glob(os.path.join(HERE, '..', 'runs', 'e28_bernstein', 'shape_*.npz')))
    S = [np.load(f) for f in fs]
    tot = [sum(int(s['count']) * s[k] for s in S) / 1296 for k in ('Cs', 'Csa', 'Cn', 'Cna')]
    # replace the k <= 2 coefficients by the exact rational values of e31 (averaged)
    ex = {}
    for f in sorted(glob.glob(os.path.join(HERE, '..', 'runs', 'e31_lowk', 'shape_*.pkl'))):
        d = pickle.load(open(f, 'rb')); w = Fr(d['count'], 1296)
        for key, val in d['C'].items():
            ex[key] = ex.get(key, Fr(0)) + w * val
    Cs, Csa, Cn, Cna = tot
    # arrays are indexed by k (number of signal keys); e31 keys are (i, k+2) signal, (i, k+1, n) noise
    Cs[:, :3] = 0.0; Cn[:, :3, :] = 0.0; Csa[:, :3] = 0.0; Cna[:, :3, :] = 0.0
    for key, val in ex.items():
        if key[0] == 's':
            Cs[key[1] - E.TS, key[2] - 2] = float(val); Csa[key[1] - E.TS, key[2] - 2] = abs(float(val))
        else:
            Cn[key[1] - E.TS, key[2] - 1, key[3]] = float(val); Cna[key[1] - E.TS, key[2] - 1, key[3]] = abs(float(val))
    return Cs, Csa, Cn, Cna, ex


def series_coeffs(t, M=8):
    """r_m and the |.|-sum (for the rounding allowance) for m <= M"""
    c, A, B, q, kd = t['c'], t['A'].astype(int), t['B'].astype(int), t['q'], t['kind']
    r = np.zeros(M + 1); mag = np.zeros(M + 1)
    sel = A <= M
    for cc, a, b, qq, kk in zip(c[sel], A[sel], B[sel], q[sel], kd[sel]):
        if kk == 0:
            g = [1.0] + [0.0] * M
        elif kk == 2:
            g = [1 / C0] + [0.0] * M
        else:                                   # (1-x)/(C0 + x(q-C0))
            rr = -(qq - C0) / C0; h = [rr ** j / C0 for j in range(M + 1)]
            g = [h[0]] + [h[j] - h[j - 1] for j in range(1, M + 1)]
        for m in range(a, M + 1):
            s = 0.0; sa = 0.0
            for l in range(0, m - a + 1):
                term = math.comb(b, l) * (-1) ** l * g[m - a - l]
                s += term; sa += abs(term)
            r[m] += cc * s; mag[m] += abs(cc) * sa
    return r, mag


def majorant(t, e):
    A, B, kd, q = t['A'], t['B'], t['kind'], t['q']
    rho0 = np.abs(q - C0) / C0
    psim = np.where(kd == 0, 1.0, np.where(kd == 2, 1 / C0, (1 + e) / (C0 * (1 - rho0 * e))))
    return (np.abs(t['c']) * e ** A * (1 + e) ** B * psim).sum()


if __name__ == '__main__':
    Cs, Csa, Cn, Cna, ex = load_average()
    t = E.terms(Cs, Csa, Cn, Cna)
    out = {}
    # exact low orders
    r3 = sum((v if k[0] == 's' else v / Fr(13, 50)) for k, v in ex.items() if (k[2] if k[0] == 's' else k[2] + 1) == 3) / 50
    r4 = sum((v if k[0] == 's' else v / Fr(13, 50)) for k, v in ex.items() if (k[2] if k[0] == 's' else k[2] + 1) == 4) / 50
    out['r3_exact'], out['r4_exact'] = str(r3), str(r4)
    assert r3 == 0 and r4 == 0
    r, mag = series_coeffs(t, 8)
    err = 1e-9 * mag + 1e-12                      # generous rounding allowance per coefficient
    out['r5..r8'] = r[5:].tolist(); out['err'] = err[5:].tolist()
    e = 0.3
    assert (np.abs(t['q'] - C0) / C0 * e).max() < 1
    Rm = majorant(t, e)
    best = None
    for a1 in [10 ** (-x / 4) for x in range(4, 40)]:
        low = r[5] - err[5] - sum((abs(r[m]) + err[m]) * a1 ** (m - 5) for m in range(6, 9))
        tail = Rm * (a1 / e) ** 9 / (1 - a1 / e) / a1 ** 5
        if low - tail > 0:
            best = a1; break
    out['near0'] = dict(a1=best, majorant_e=e, Rmaj=Rm, r5=r[5])
    print('near zero: positive on (0,', best, ']  r5 =', r[5], ' Rmaj =', Rm, flush=True)
    # [a1, 1]: bisection certificate on P_b itself (a0 = 0)
    res = E.certify(t, best, 1.0, n0=2000, maxdepth=40)
    out['interval'] = dict(certified=res['certified_intervals'], failed=res['failed'][:10], nfailed=len(res['failed']))
    print('interval [a1,1]:', out['interval'], flush=True)
    json.dump(out, open(os.path.join(HERE, '..', 'runs', 'e32_certify_average.json'), 'w'), indent=1, default=float)
