"""
E35 c2_mech -- table-level quantities for the c2 pull.
class_stats(succ): absorption-weighted list of (absorb, cls, pi, Z, D) per recurrent class.
Lcoef(alpha): ln T/T coefficient from the b_sig remainder  L = -alpha^2 b E[sum_y G_y/(alpha pi_y + b)],
              G_y = sum_s pi_s^2 D(s,y).
"""
import os, sys, math, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES, B_SIG, recurrent_classes

def P4_of(succ):
    P4 = np.zeros((4, 4))
    for s in range(4):
        for u in succ[s]:
            P4[s, u] += 0.5
    return P4

def class_stats(succ):
    P4 = P4_of(succ); Pn = np.linalg.matrix_power(P4, 64); out = []
    for c in recurrent_classes(succ):
        absorb = 0.25 * Pn[:, list(c)].sum(); k = len(c); P = P4[np.ix_(c, c)]
        A = np.vstack([P.T - np.eye(k), np.ones((1, k))])
        pi = np.linalg.lstsq(A, np.r_[np.zeros(k), 1.0], rcond=None)[0]
        Z = np.linalg.inv(np.eye(k) - P + np.outer(np.ones(k), pi))
        out.append((absorb, list(c), pi, P, Z, Z - np.eye(k)))
    return out

def Lcoef_table(succ, alpha, b=B_SIG):
    tot = 0.0
    for absorb, c, pi, P, Z, D in class_stats(succ):
        G = (pi[:, None] ** 2 * D).sum(0)
        tot += absorb * (-alpha ** 2 * b * (G / (alpha * pi + b)).sum())
    return tot

if __name__ == '__main__':
    for a in (0.2, 0.6, 1.0):
        L = np.array([Lcoef_table(t, a) for t in TABLES])
        print(a, 'E L', L.mean(), ' 2ln2 E L', 2*math.log(2)*L.mean(), ' min', L.min(), 'max', L.max(), ' frac>0', (L > 1e-15).mean())
