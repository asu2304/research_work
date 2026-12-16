"""
E35 c2_expand -- exact rational table averages for the b_sig -> 0 limit of the 1/T coefficient:
    beta_0(P, alpha) = alpha^2 * [ |pi|^2 * N_tr  -  (1-alpha)/(1+alpha) * (|pi|^2 - 1/4) ]
  N_tr = expected number of transient signal tokens (first signal token uniform), |pi|^2 = sum_s pi_s^2.
The 3 two-class tables have P_c = 0 exactly (tokens i.i.d. given the class) and are counted with weight 0.
"""
import sys, os, json
from fractions import Fraction as F
import sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES, recurrent_classes

def exact_table(succ):
    cls = recurrent_classes(succ)
    if len(cls) > 1:
        return None
    c = list(cls[0]); tr = [s for s in range(4) if s not in c]
    P = sp.zeros(4, 4)
    for s in range(4):
        for u in succ[s]:
            P[s, u] += sp.Rational(1, 2)
    k = len(c); Pc = P.extract(c, c)
    A = (Pc.T - sp.eye(k)).col_join(sp.ones(1, k))
    pi_c = A.solve_least_squares(sp.Matrix([0] * k + [1])) if False else (A.T * A).inv() * A.T * sp.Matrix([0] * k + [1])
    pi = [sp.Rational(0)] * 4
    for n, s in enumerate(c):
        pi[s] = sp.nsimplify(pi_c[n])
    n2 = sum(p ** 2 for p in pi)
    if tr:
        PT = P.extract(tr, tr)
        Ntr = sp.Rational(1, 4) * sum((sp.eye(len(tr)) - PT).inv() * sp.ones(len(tr), 1))
    else:
        Ntr = sp.Rational(0)
    return dict(pi=pi, n2=n2, Ntr=Ntr, ntr=len(tr))

if __name__ == '__main__':
    rows = [exact_table(t.tolist()) for t in TABLES]
    ok = [r for r in rows if r is not None]
    c1 = sum(r['n2'] * r['Ntr'] for r in ok) / 1296
    c2 = sum(r['n2'] - sp.Rational(1, 4) for r in ok) / 1296
    print('E[|pi|^2 N_tr] =', c1, float(c1))
    print('E[|pi|^2 - 1/4] =', c2, float(c2))
    print('c1 - c2 =', c1 - c2, float(c1 - c2))
    by = {}
    for r in ok:
        by.setdefault(r['ntr'], []).append(r)
    for k, v in sorted(by.items()):
        print(k, 'transient states:', len(v), 'tables; E|pi|^2', float(sum(r['n2'] for r in v) / len(v)),
              'E N_tr', float(sum(r['Ntr'] for r in v) / len(v)))
    json.dump(dict(c1=str(c1), c2=str(c2)), open(os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_expand', 'exact_c1_c2.json'), 'w'))
