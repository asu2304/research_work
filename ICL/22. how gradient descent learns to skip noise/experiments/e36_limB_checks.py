"""E36 limB: internal checks of the engine.
  fd      central finite differences of L_inf (engine rebuilt at theta +- h) vs autograd G (one orbit + average)
  gate    b2 = c2 = 0  =>  G_p = G_a1 = 0 ;   alpha = 1  =>  G_a1 = G_a2 = 0
  perfect engine at p=9, a1=-60 vs the closed form (e36_limB_closed.perfect)
  p0      p -> 0+: engine G at small p vs the p=0 closed form; theta=0: G_a2 = -P_a(inf)
  a1zero  key side F(u) from merged contexts vs the exact transfer operator at a1 = 0
"""
import sys, os, time, math, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e36_limB_engine as E
import e36_limB_closed as C
np.set_printoptions(precision=8, suppress=False, linewidth=160)
what = sys.argv[1]
KW = dict(eps=1e-6, hA=1e-4, hC=1e-4)

if what == 'fd':
    reps, counts = E.shapes()
    for th, al, orb in [([2.315, -7.862, -3.074, 6.941, 4.098], 0.6, 37), ([1.0, -3.0, -2.0, 5.0, 3.0], 0.4, 5),
                        ([3.0, -12.0, -3.0, 9.0, 5.0], 0.8, 60)]:
        tab = reps[orb]
        KF = dict(eps=1e-7, hA=1e-5, hC=1e-5)
        L0, G, n, _, _ = E.ginf_table(th, al, tab, **KF)
        fd = []
        for k in range(5):
            h = 1e-3
            tp = list(th); tp[k] += h; tm = list(th); tm[k] -= h
            fd.append((E.ginf_table(tp, al, tab, **KF)[0] - E.ginf_table(tm, al, tab, **KF)[0]) / (2 * h))
        print('fd orbit', orb, th, al, '\n  autograd', G, '\n  fd      ', np.array(fd), '\n  diff', G - np.array(fd), flush=True)

if what == 'gate':
    for th, al in [([2.0, -5.0, -2.0, 0.0, 0.0], 0.6), ([0.7, -1.0, -1.0, 0.0, 0.0], 0.3)]:
        print('gate', th, al, E.ginf(th, al, **KW)['G'], flush=True)
    for th in ([2.0, -5.0, -2.0, 5.0, 2.0], [0.8, -1.0, 0.0, 1.0, 0.8], [4.0, 0.0, 0.0, 5.0, -0.2]):
        print('alpha=1', th, E.ginf(th, 1.0, **KW)['G'], flush=True)

if what == 'perfect':
    for th, al in [([9, -60, -3, 7, 4], 0.6), ([9, -60, -1, 2, 1], 0.3), ([9, -60, -5, 12, 6], 0.9)]:
        a = C.perfect(th, al); b = E.ginf(th, al, **KW)
        print('perfect', th, al, '\n  closed', a['G'], a['L'], '\n  engine', b['G'], b['L'], flush=True)

if what == 'p0':
    for al in (0.2, 0.6, 0.8):
        a = E.ginf([0, 0, 0, 0, 0], al)['G'][2]
        print('theta=0 alpha', al, 'G_a2 =', a, flush=True)
    th = [0, 0, -1.0, 2.0, 1.5]
    print('p=0 closed', E.ginf(th, 0.6)['G'], flush=True)
    for p in (1.0, 0.7, 0.5, 0.4):
        t = list(th); t[0] = p
        t0 = time.time()
        try:
            r = E.ginf(t, 0.6, eps=1e-6, hA=1e-4, hC=1e-4)
            print('p', p, r['G'], r['n_ctx_max'], '%.0fs' % (time.time() - t0), flush=True)
        except RuntimeError as e:
            print('p', p, 'FAIL', e, flush=True)

if what == 'a1zero':
    reps, counts = E.shapes()
    for th, al, orb in [([1.5, 0.0, -2.0, 6.0, 3.0], 0.6, 37), ([0.8, 0.0, -1.0, 4.0, 2.0], 0.4, 12),
                        ([3.0, 0.0, -3.0, 9.0, 4.0], 0.8, 60)]:
        P = E.Pmat(reps[orb])
        for cls, a_c, pi in E.closed_classes(P):
            ctx = E.contexts(P, pi, cls, th[0], th[1], al, **KW)
            rng = np.random.default_rng(0)
            # query vectors of the actual kind u = b2 e_v + c2 rho_q
            idx = rng.choice(len(ctx['w']), 200, p=ctx['w'] / ctx['w'].sum())
            U = th[4] * ctx['rho'][idx]
            U[np.arange(100), ctx['s1'][idx[:100]]] += th[3]
            K_ex = C.keyside_a1zero(U, P, pi, cls, th[0], al, th[2])
            Mk = np.concatenate([ctx['w'][:, None] * al * P[ctx['s1']],
                                 (ctx['w'] * (1 - al))[:, None] * math.exp(th[2])], 1)
            K_en = np.exp(U @ ctx['rho'].T) @ Mk
            F_ex = K_ex / K_ex.sum(1, keepdims=True); F_en = K_en / K_en.sum(1, keepdims=True)
            print('a1=0', th, al, 'orbit', orb, 'class', cls, 'nctx', len(ctx['w']),
                  'max|logK diff| %.2e  max|F diff| %.2e' % (np.abs(np.log(K_ex / K_en)).max(), np.abs(F_ex - F_en).max()),
                  flush=True)
