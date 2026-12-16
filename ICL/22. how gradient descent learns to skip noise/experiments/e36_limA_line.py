"""
E36 limA -- exact closed form of G_inf on the line theta = (p, 0, a2, 0, 0)  (layer 2 attention uniform up to the
a2 veto, layer 1 without veto => r = N / G is LINEAR in N, so only first moments E[N 1[z]] are needed).

    G_p = G_a1 = 0 (gating, exact),   G_a2 = n_a(1-n_a)(a E[w pi_y] - (1-a)/(n_a + 4 b_n))
    G_b2 = -a(1-n_a) sum_{z,s} pi_z a P(z,s) sum_y P(s,y) w_y Cov(y, s)
    G_c2 = -a(1-n_a) sum_{z,a'} R[z,a'] sum_y Ptgt(z,y) w_y Cov(y, a')
    Cov(y, s) = Cov_kappa(P(z_k, y), r_k[s]) = sum_z P(z,y) R[z,s] - pi_y rbar_s ,   R = E[r 1[z]] = M / G,
    M = (I - e^{-p} K)^{-1} e^{-p} a diag(pi),  K = (1-a) I + a P^T,  w_y = 1/((1-n_a) pi_y + b_s).

Small-p limit: G_b2 / p -> -a^3 S(a) (checked numerically below against the table quantity S of proof 7).
Run: python e36_limA_line.py  -> runs/e36_field/limA/line_check.json
"""
import json, math, os
import numpy as np
from e36_limA_core import class_decomposition, stationary, bias, class_eval

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'runs', 'e36_field', 'limA', 'line_check.json')


def line_class(P, alpha, p, a2=0.0):
    k = len(P)
    bs, bn = bias(alpha)
    na = (1 - alpha) * math.exp(a2) / (alpha + (1 - alpha) * math.exp(a2))
    pi = stationary(P)
    q = math.exp(-p)
    K = (1 - alpha) * np.eye(k) + alpha * P.T
    M = np.linalg.solve(np.eye(k) - q * K, q * alpha * np.diag(pi))
    G = 1 / math.expm1(p)
    R = M / G
    rbar = R.sum(0)
    Cov = P.T @ R - np.outer(pi, rbar)                  # Cov[y, s]
    w = 1 / ((1 - na) * pi + bs)
    Gb2 = -alpha * (1 - na) * sum(pi[z] * alpha * P[z, s] * (P[s] * w * Cov[:, s]).sum() for z in range(k) for s in range(k))
    Ptgt = (1 - alpha) * P + alpha * P @ P               # law of y given the query's pre-state z (signal target)
    Gc2 = -alpha * (1 - na) * sum(R[z, a] * (Ptgt[z] * w * Cov[:, a]).sum() for z in range(k) for a in range(k))
    Ga2 = na * (1 - na) * (alpha * (pi * w * pi).sum() - ((1 - alpha) / (na + 4 * bn) if alpha < 1 else 0.0))
    return np.array([0.0, 0.0, Ga2, Gb2, Gc2])


def S_class(P, alpha):
    k = len(P)
    pi = stationary(P)
    Z = np.linalg.inv(np.eye(k) - P + np.outer(np.ones(k), pi))
    D = Z - np.eye(k)
    C = (pi[:, None] ** 2 * P * D).sum(0)
    return (C / (alpha * pi + bias(alpha)[0])).sum()


def main():
    mats, W = class_decomposition()
    cw = W.mean(0)
    res = dict(engine_check=[], small_p=[])
    # 1) closed form vs the atom engine at moderate p (all classes, table average)
    for alpha, p in [(0.6, 1.0), (0.8, 0.7), (1.0, 1.5), (0.4, 2.0)]:
        th = np.array([p, 0, 0, 0, 0.0])
        cf = sum(cw[c] * line_class(P, alpha, p) for c, P in enumerate(mats))
        en = sum(cw[c] * class_eval(P, alpha, th, h=0.02, hr=0.02, budget=3000, key_budget=4000, tol=1e-8)['G']
                 for c, P in enumerate(mats))
        res['engine_check'].append(dict(alpha=alpha, p=p, closed=cf.tolist(), engine=en.tolist(),
                                        maxdiff=float(np.abs(cf - en).max())))
        print('engine check', alpha, p, np.array2string(cf, precision=7), np.array2string(en, precision=7), flush=True)
    # 2) small p: G_b2 / p  vs  -alpha^3 E[S]
    for alpha in [0.2, 0.4, 0.6, 0.8, 1.0]:
        ES = sum(cw[c] * S_class(P, alpha) for c, P in enumerate(mats))
        row = dict(alpha=alpha, minus_a3_ES=-alpha ** 3 * ES, ratio={})
        for p in [1.0, 0.1, 0.01, 0.001, 1e-4]:
            g = sum(cw[c] * line_class(P, alpha, p) for c, P in enumerate(mats))
            row['ratio'][str(p)] = dict(Gb2_over_p=g[3] / p, Gc2_over_p=g[4] / p, Ga2=g[2])
        res['small_p'].append(row)
        print('alpha', alpha, '-a^3 E[S] =', -alpha ** 3 * ES, ' G_b2/p:',
              [round(v['Gb2_over_p'], 6) for v in row['ratio'].values()], ' G_c2/p:',
              [round(v['Gc2_over_p'], 6) for v in row['ratio'].values()], flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    main()
