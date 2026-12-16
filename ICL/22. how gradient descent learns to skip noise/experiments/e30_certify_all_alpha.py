"""
E30 -- certify P_b(alpha) > 0 for EVERY alpha in an interval (not a grid), from the e28 coefficients.

Every term of P_b is  c * alpha^A (1-alpha)^B * psi(alpha)  with A = k+2, B = i-k and
    psi = 1                                   (signal target; its weight is alpha-free, folded into c)
    psi = (1-alpha) / (q alpha + c0 (1-alpha)) (noise target with q = n/i > 0;  w = alpha psi / (1-alpha))
    psi = 1/c0                                 (noise target, q = 0)
psi is smooth on [0,1] and psi' = -q / D^2,  D = q alpha + c0 (1-alpha).
With a0 = the smallest A carrying a nonzero coefficient, Rt(alpha) = P_b(alpha) / alpha^a0 is smooth on [0,1].
On an interval [lo,hi]:   Rt(alpha) >= Rt(mid) - L (hi-lo)/2 - E,
    L = sum |c| * max |d/dalpha (alpha^(A-a0) (1-alpha)^B psi)|   (bounded factor by factor),
    E = delta * sum |c|_abs * max(basis*psi)   (rounding of the float coefficients, delta = 1e-9 -- far above
        the ~1e-13 actually incurred; checked by 64- vs 80-bit runs).
Intervals are bisected until the bound is positive. Output: the list of certified intervals.
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C0, T, TS, DELTA = 0.26, 100, 50, 1e-9


def terms(Cs, Csa, Cn, Cna):
    """flatten into arrays c, cabs, A, B, q, kind (0 signal, 1 noise q>0, 2 noise q=0)"""
    R, K = Cs.shape
    r, k = np.nonzero((Cs != 0) | (Csa != 0))
    i = TS + r
    keep = k <= i
    r, k, i = r[keep], k[keep], i[keep]
    c1, ca1, A1, B1, q1, k1 = Cs[r, k], Csa[r, k], k + 2., (i - k) * 1., np.zeros(len(r)), np.zeros(len(r), int)
    r2, k2, n2 = np.nonzero((Cn != 0) | (Cna != 0))
    i2 = TS + r2
    keep = k2 <= i2
    r2, k2, n2, i2 = r2[keep], k2[keep], n2[keep], i2[keep]
    c2, ca2 = Cn[r2, k2, n2], Cna[r2, k2, n2]
    return dict(c=np.concatenate([c1, c2]) / (T - TS), ca=np.concatenate([ca1, ca2]) / (T - TS),
                A=np.concatenate([A1, k2 + 2.]), B=np.concatenate([B1, (i2 - k2) * 1.]),
                q=np.concatenate([q1, n2 / i2]), kind=np.concatenate([k1, np.where(n2 == 0, 2, 1)]))


def _psi(t, x):
    D = t['q'] * x + C0 * (1 - x)
    k = t['kind']
    Ds = np.where(k == 1, D, 1.0)
    p = np.where(k == 0, 1.0, np.where(k == 2, 1 / C0, (1 - x) / Ds))
    dp = np.where(k == 1, -t['q'] / Ds ** 2, 0.0)
    return p, dp


def value(t, a0, x, deriv=False):
    A, B = t['A'] - a0, t['B']
    p, dp = _psi(t, x)
    xa = x ** A; ya = (1 - x) ** B
    v = (t['c'] * xa * ya * p).sum()
    if not deriv:
        return v
    # d/dx [x^A (1-x)^B p] = A x^(A-1)(1-x)^B p - B x^A (1-x)^(B-1) p + x^A (1-x)^B p'
    xa1 = np.where(A > 0, x ** np.maximum(A - 1, 0), 0.0)
    ya1 = np.where(B > 0, (1 - x) ** np.maximum(B - 1, 0), 0.0)
    d = (t['c'] * (A * xa1 * ya * p - B * xa * ya1 * p + xa * ya * dp)).sum()
    return v, d


def interval_ok(t, a0, lo, hi):
    """second order: R(x) >= R(m) - |R'(m)| h/2 - M2 h^2/8 - E  on [lo,hi], h = hi-lo"""
    m = 0.5 * (lo + hi); h = hi - lo
    v, d = value(t, a0, m, deriv=True)
    A, B = t['A'] - a0, t['B']
    kind, q = t['kind'], t['q']
    Dmin = np.minimum(q * lo + C0 * (1 - lo), q * hi + C0 * (1 - hi))
    Dm = np.where(kind == 1, Dmin, 1.0)
    pmax = np.where(kind == 0, 1.0, np.where(kind == 2, 1 / C0, (1 - lo) / Dm))
    p1 = np.where(kind == 1, q / Dm ** 2, 0.0)
    p2 = np.where(kind == 1, 2 * q * np.abs(q - C0) / Dm ** 3, 0.0)
    X = lambda e: np.where(e > 0, hi ** np.maximum(e, 0), np.where(e == 0, 1.0, 0.0))     # max x^e, e>=0 ; 0 if e<0
    Y = lambda e: np.where(e > 0, (1 - lo) ** np.maximum(e, 0), np.where(e == 0, 1.0, 0.0))
    M2 = (A * (A - 1) * X(A - 2) * Y(B) * pmax + 2 * A * B * X(A - 1) * Y(B - 1) * pmax
          + B * (B - 1) * X(A) * Y(B - 2) * pmax + 2 * A * X(A - 1) * Y(B) * p1
          + 2 * B * X(A) * Y(B - 1) * p1 + X(A) * Y(B) * p2)
    M2 = (np.abs(t['c']) * M2).sum()
    E = DELTA * (np.abs(t['ca']) * X(A) * Y(B) * pmax).sum()
    return v - abs(d) * h / 2 - M2 * h * h / 8 - E > 0, v


def certify(t, lo=0.0, hi=1.0, n0=200, maxdepth=30, maxsteps=2_000_000):
    # maxsteps: a table whose pull is exactly 0 somewhere (e.g. two closed classes, at alpha = 1) can never be
    # certified '> 0' there and would bisect forever; stop and report the remaining intervals as failed
    nz = t['c'] != 0
    a0 = t['A'][nz].min()
    sel = t['A'] == a0
    lead = (t['c'][sel] * np.where(t['kind'][sel] == 0, 1.0, 1 / C0)).sum()
    stack = [(lo + (hi - lo) * j / n0, lo + (hi - lo) * (j + 1) / n0, 0) for j in range(n0)]
    ok_count, bad = 0, []
    steps = 0
    while stack:
        steps += 1
        if steps > maxsteps:
            bad += [(a, b, float('nan')) for a, b, _ in stack]; break
        a, b, dpt = stack.pop()
        ok, v = interval_ok(t, a0, a, b)
        if ok:
            ok_count += 1
        elif dpt < maxdepth and v > 0:
            m = 0.5 * (a + b); stack += [(a, m, dpt + 1), (m, b, dpt + 1)]
        else:
            bad.append((a, b, float(v)))
    return dict(a0=float(a0), lead=float(lead), certified_intervals=ok_count, failed=bad)


if __name__ == '__main__':
    files = sorted(glob.glob(os.path.join(HERE, '..', 'runs', 'e28_bernstein', 'shape_*.npz')))
    assert len(files) == 66, len(files)
    shapes = [np.load(f, allow_pickle=True) for f in files]
    tot = [sum(int(s['count']) * s[k] for s in shapes) / 1296 for k in ('Cs', 'Csa', 'Cn', 'Cna')]
    out = {}
    # per shape
    from e26_exact_pull_dp import trans_matrix
    rows = []
    sub = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else range(len(files))
    for jj in sub:
        f, s = files[jj], shapes[jj]
        t = terms(s['Cs'], s['Csa'], s['Cn'], s['Cna'])
        sh = s['shape'].tolist()
        rr = {}
        for lo in (0.05,):
            rr[lo] = certify(t, lo, 1.0)
        rows.append(dict(file=os.path.basename(f), shape=sh, count=int(s['count']),
                         from005=dict(failed=len(rr[0.05]['failed']), first_failed=rr[0.05]['failed'][:3])))
        print(rows[-1], flush=True)
    out['shapes'] = rows
    tag = sys.argv[1].replace(',', '_')[:40] if len(sys.argv) > 1 else 'all'
    json.dump(out, open(os.path.join(HERE, '..', 'runs', f'e30_certify_{tag}.json'), 'w'), indent=1, default=float)
