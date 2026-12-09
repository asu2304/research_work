"""
E25b -- Exact (rational-arithmetic) check that the long-context recency push is positive for EVERY
alpha in (0, 1].

From e25 / the skip-seed note: at leading order in the context length,
    -dL/dp |_{theta_1}  =  eta * (alpha^3 / 2) * ( E[S(alpha)] + E[R(alpha)] ) * (1 + o(1)),
    S(alpha) = sum_y C_y / (alpha pi_y + b),   C_y = sum_s pi_s^2 P(s,y) (Z-I)(s,y)   (b2 route)
    R(alpha) = sum_y K_y / (alpha pi_y + b),   K_y = pi_y sum_s pi_s^2 (Z-I)(s,y)    (c2 route)
with b = b_sig = 1/100, and E the average over the table distribution (each state's successor pair
uniform among the 6 pairs; first signal state uniform; a sequence ends in recurrent class c with
its exact absorption probability). C_y, K_y do not depend on alpha, so E[S] + E[R] is ONE rational
function of alpha. We build it exactly and count its real roots on (0, 1] (Sturm, via sympy).
"""
import itertools, json, os, sys
import sympy as sp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import five as M

pairs = list(itertools.combinations(range(4), 2))
Q_ = lambda e: sp.Rational(sp.cancel(sp.together(e)))   # strict: must be an exact rational
half = sp.Rational(1, 2); b = sp.Rational(1, 100); al = sp.symbols('alpha', positive=True)


def analyse(succ):
    P = sp.zeros(4, 4)
    for s in range(4):
        for v in succ[s]:
            P[s, v] += half
    reach = [[False] * 4 for _ in range(4)]
    Q = sp.eye(4)
    for _ in range(4):
        Q = Q * P
        for s in range(4):
            for u in range(4):
                reach[s][u] = reach[s][u] or Q[s, u] != 0
    cls = []
    for s in range(4):
        Rs = [u for u in range(4) if reach[s][u]]
        if s in Rs and all(reach[u][s] for u in Rs) and tuple(Rs) not in cls:
            cls.append(tuple(Rs))
    rec = set(u for c in cls for u in c); tr = [u for u in range(4) if u not in rec]
    out = []
    for c in cls:
        # absorption probability into c from each state: h = P h on transients, 1 on c, 0 on other classes
        h = {u: (sp.Integer(1) if u in c else sp.Integer(0)) for u in rec}
        if tr:
            hs = sp.symbols(f'h0:{len(tr)}'); hv = dict(zip(tr, hs))
            eqs = [sp.Eq(hv[t], sum(P[t, u] * (hv[u] if u in hv else h[u]) for u in range(4))) for t in tr]
            sol = sp.solve(eqs, hs, dict=True)[0]
            for t in tr:
                h[t] = sol[hv[t]]
        wt = Q_((sum(h[u] for u in range(4)) / 4))
        k = len(c); Pc = P.extract(list(c), list(c))
        ns = (Pc.T - sp.eye(k)).nullspace()            # irreducible class: one-dimensional
        assert len(ns) == 1
        pi = ns[0] / sum(ns[0])
        D = (sp.eye(k) - Pc + sp.ones(k, 1) * pi.T).inv() - sp.eye(k)
        C = [Q_((sum(pi[s] ** 2 * Pc[s, y] * D[s, y] for s in range(k)))) for y in range(k)]
        K = [Q_((pi[y] * sum(pi[s] ** 2 * D[s, y] for s in range(k)))) for y in range(k)]
        out.append((wt, [pi[y] for y in range(k)], C, K))
    return out


coefS, coefR = {}, {}                 # pi_y value -> summed weight * C_y (resp. K_y)
n = 0
for tab in itertools.product(pairs, repeat=4):
    for wt, pis, C, K in analyse(tab):
        for py, cy, ky in zip(pis, C, K):
            coefS[py] = coefS.get(py, 0) + wt * cy / len(pairs) ** 4
            coefR[py] = coefR.get(py, 0) + wt * ky / len(pairs) ** 4
        n += 1
ES = sum(Q_(v) / (al * k + b) for k, v in coefS.items())
ER = sum(Q_(v) / (al * k + b) for k, v in coefR.items())
res = {'n_table_class_pairs': n, 'distinct_pi_values': sorted(str(k) for k in coefS)}
for name, F in (('E[S]', ES), ('E[R]', ER), ('E[S]+E[R]', ES + ER)):
    num, den = sp.fraction(sp.together(F))
    num = sp.Poly(sp.expand(num), al, domain='QQ'); den = sp.Poly(sp.expand(den), al, domain='QQ')
    roots_num = [r for r in sp.real_roots(num) if 0 < r <= 1]
    roots_den = [r for r in sp.real_roots(den) if 0 < r <= 1]
    vals = {str(a): float(F.subs(al, sp.Rational(a))) for a in ('1/5', '3/5', '1')}
    res[name] = {'roots_of_numerator_in_(0,1]': [float(r) for r in roots_num],
                 'roots_of_denominator_in_(0,1]': [float(r) for r in roots_den], 'values': vals}
    print(f"{name}: numerator roots in (0,1]: {len(roots_num)} | denominator roots in (0,1]: {len(roots_den)} | "
          f"values at 1/5, 3/5, 1: {vals}", flush=True)
json.dump(res, open(os.path.join(M.F22, 'runs', 'e25b_recency_constant_exact.json'), 'w'), indent=1)
