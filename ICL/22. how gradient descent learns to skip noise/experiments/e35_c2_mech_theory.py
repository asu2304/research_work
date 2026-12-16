"""
E35 c2_mech -- the O(1/T) coefficient of the c2 pull from (P, alpha).   (see runs/e35_theory/c2_mech/REPORT.md)

  P_c = (2 ln2 / T) c(P,alpha) + (2 ln2 lnT / T) L(P,alpha) + o(1/T)

  c = c_tau + c_N  (+ O(b_sig) remainder c_b)
    c_tau = alpha^2 |pi|^2 E[n_tau]                                   forgotten (transient) tokens, >= 0
    c_N   = -(1-gN)(1-alpha) alpha^2 (|pi|^2 - 1/4)                    noise keys: self-exclusion minus key-0 self-inclusion, <= 0
    gN    = alpha/(alpha+1+4 b_sig)                                    share of a noise target's gradient left after b_noise
  n_tau = number of transient signal tokens ever emitted;  E[n_tau ; C] = u_tau^T (I-P_tautau)^{-1} h_C,  u = 1/4.
  L = -alpha^2 b_sig sum_y G_y/(alpha pi_y + b_sig),  G_y = sum_s pi_s^2 D(s,y)  (b_sig remainder of the b2-type log term)
Exact rational table averages:  A = E_tab[|pi|^2 n_tau],  B = E_tab[|pi|^2] - 1/4  ->  E c = alpha^2 (A - (1-gN)(1-alpha) B).
"""
import os, sys, math
from fractions import Fraction as Fr
import numpy as np
import sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES, B_SIG, recurrent_classes
from e35_c2_mech_tables import P4_of, class_stats, Lcoef_table

def exact_parts(succ):
    """exact rationals: list over closed classes C of (absorb_C, E[n_tau 1_C], |pi_C|^2)"""
    P = sp.zeros(4, 4)
    for s in range(4):
        for u in succ[s]:
            P[s, u] += sp.Rational(1, 2)
    cls = recurrent_classes(succ); rec = sorted(set(sum([list(c) for c in cls], [])))
    tau = [s for s in range(4) if s not in rec]
    out = []
    for c in cls:
        k = len(c); Pc = P.extract(list(c), list(c))
        A = (Pc.T - sp.eye(k)).col_join(sp.ones(1, k)); rhs = sp.zeros(k, 1).col_join(sp.Matrix([1]))
        pi = (A.T * A).LUsolve(A.T * rhs)
        pp = sum(p ** 2 for p in pi)
        if tau:
            Ptt = P.extract(tau, tau); PtC = P.extract(tau, list(c))
            Ninv = (sp.eye(len(tau)) - Ptt).inv()
            hC = Ninv * PtC * sp.ones(k, 1)
            en = (sp.ones(1, len(tau)) * Ninv * hC)[0] / 4
            absorb = (sp.Rational(len([s for s in c]), 4) + sum(hC) / 4)
        else:
            en = sp.Integer(0); absorb = sp.Rational(k, 4)
        out.append((sp.nsimplify(absorb), sp.nsimplify(en), sp.nsimplify(pp)))
    return out

_EX = None
def exact_all():
    global _EX
    if _EX is None:
        _EX = [exact_parts(t) for t in TABLES]
    return _EX

def gN(alpha, b=B_SIG):
    return alpha / (alpha + 1 + 4 * b)

def c_parts_table(parts, alpha, b=B_SIG):
    ct = sum(float(en * pp) for _, en, pp in parts) * alpha ** 2
    cn = -(1 - gN(alpha, b)) * (1 - alpha) * alpha ** 2 * sum(float(ab * (pp - sp.Rational(1, 4))) for ab, _, pp in parts)
    return ct, cn

def AB():
    ex = exact_all()
    A = sum(sum(en * pp for _, en, pp in parts) for parts in ex) / len(ex)
    B = sum(sum(ab * pp for ab, _, pp in parts) for parts in ex) / len(ex) - sp.Rational(1, 4)
    return sp.nsimplify(A), sp.nsimplify(B)

def predict(alpha, T=None):
    ex = exact_all()
    C = np.array([c_parts_table(p, alpha) for p in ex])
    L = np.mean([Lcoef_table(t, alpha) for t in TABLES])
    r = dict(c_tau=C[:, 0].mean(), c_N=C[:, 1].mean(), c=C.sum(1).mean(), L=L)
    if T:
        r['TPc'] = 2 * math.log(2) * r['c'] + 2 * math.log(2) * math.log(T) * L
        # finite-T harmonic version: mean_{i in [T/2,T)} T/i instead of 2 ln 2
        TS = T // 2; hm = np.mean([T / i for i in range(TS, T)])
        r['TPc_harm'] = hm * r['c'] + np.mean([T * math.log(i) / i for i in range(TS, T)]) * L
    return r

if __name__ == '__main__':
    A, B = AB()
    print('A = E[|pi|^2 n_tau] =', A, '=', float(A)); print('B = E[|pi|^2]-1/4 =', B, '=', float(B))
    print('A - B =', A - B, '=', float(A - B), ' (>0 => table-average c > 0 for every alpha in (0,1])')
    ex = exact_all()
    nt = np.array([float(sum(en for _, en, _ in p)) for p in ex])
    print('fraction of tables with transient states:', (nt > 0).mean(), '  E n_tau =', nt.mean())
    for a in (0.2, 0.6, 1.0):
        for T in (100, 1000, 3000):
            r = predict(a, T); print(a, T, ' '.join(f'{k}={v:+.5f}' for k, v in r.items()))
