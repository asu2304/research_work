"""
first finite-T correction of the forgotten-token term (heuristic, first order in n_tau/i):
  E[-sum_tau U_y]_i  ~  alpha^2 |pi|^2 { E[n] - E[n^2] (1 + H_i)/(alpha i) } / i   (- eps_i, 0 <= eps_i <= E[n^2]/i^2)
because class tokens are depleted by n_tau in f (factor 1 - n/(alpha i)) and in the mean key history (1 - n H_i/(alpha i)).
E[n^2 ; C] by first-step recursion on the transient states.
"""
import os, sys, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES, recurrent_classes
from e35_c2_mech_tables import P4_of, class_stats

def moments(succ):
    P = P4_of(succ); cls = recurrent_classes(succ); rec = sorted(set(sum([list(c) for c in cls], [])))
    tau = [s for s in range(4) if s not in rec]; out = []
    for absorb, c, pi, *_ in class_stats(succ):
        if not tau:
            out.append((absorb, 0.0, 0.0, pi @ pi)); continue
        Ptt = P[np.ix_(tau, tau)]; I = np.eye(len(tau)); hC = np.linalg.solve(I - Ptt, P[np.ix_(tau, c)].sum(1))
        m1 = np.linalg.solve(I - Ptt, hC); m2 = np.linalg.solve(I - Ptt, hC + 2 * Ptt @ m1)
        out.append((absorb, m1.sum() / 4, m2.sum() / 4, pi @ pi))
    return out
MOM = [moments(t) for t in TABLES]

def tau_term(alpha, T, idx=None, eps=0.0):
    idx = range(len(TABLES)) if idx is None else idx
    TS = T // 2; H = np.cumsum(1.0 / np.arange(1, T + 1))
    lead = np.mean([sum(pp * e1 for _, e1, _, pp in MOM[k]) for k in idx]) * alpha ** 2
    sec = np.mean([sum(pp * e2 for _, _, e2, pp in MOM[k]) for k in idx]) * alpha ** 2
    e2 = np.mean([sum(e2 for _, _, e2, _ in MOM[k]) for k in idx])
    v = np.mean([T * (lead - sec * (1 + H[i - 1]) / (alpha * i)) / i - eps * T * e2 / i ** 2 for i in range(TS, T)])
    return np.mean([T / i for i in range(TS, T)]) * lead, v

if __name__ == '__main__':
    for a in (0.2, 0.6, 1.0):
        for T in (100, 1000, 3000):
            print(a, T, 'asymptotic %.4f  first-order corrected %.4f  (with eps=E n^2/i^2: %.4f)' % (*tau_term(a, T), tau_term(a, T, eps=1.0)[1]))
