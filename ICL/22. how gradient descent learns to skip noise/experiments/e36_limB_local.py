"""E36 limB: the limiting closed forms against the engine.
  perfect  : G_perf(a2,b2,c2)  (closed form, G_p = G_a1 = 0)
  cliff    : contexts rho = e_{s1}/(kappa_{d1} + 1 - eta)              (most recent signal only, exact noise leak)
  local    : + recency leak of the second signal to O(lambda)           (two-signal + cliff model)
  engine   : full G_inf
Also the scaling check: at fixed (a2,b2,c2), G - G_perf vs lambda = e^{-p} and eta^gamma, gamma = ln(1/(1-alpha))/p.
Writes runs/e36_field/limB/local_vs_engine.json"""
import sys, os, json, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e36_limB_engine as E, e36_limB_closed as C
np.set_printoptions(precision=7, linewidth=170)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs', 'e36_field', 'limB', 'local_vs_engine.json')
KW = dict(eps=1e-7, hA=1e-5, hC=1e-5)
res = {}
mode = sys.argv[1] if len(sys.argv) > 1 else 'traj'
if mode == 'traj':
    tp = json.load(open(os.path.join(os.path.dirname(OUT), '..', 'sim', 'test_points.json')))
    pts = [(p['id'], p['theta'], p['alpha']) for p in tp['traj'] + tp['random']
           if p['theta'][0] >= 2.0 and p['theta'][1] <= -4]
else:   # scaling: fixed layer-2 numbers, p and a1 swept
    pts = []
    for p in (3.0, 4.0, 5.0, 6.0, 8.0):
        pts.append((f'scal_p{p}', [p, -8 * p, -3.0, 7.0, 4.0], 0.6))      # horizon fixed at 9
    for a1 in (-10.0, -15.0, -20.0, -30.0, -40.0):
        pts.append((f'scal_a1{a1}', [4.0, a1, -3.0, 7.0, 4.0], 0.6))
for pid, th, al in pts:
    r = dict(theta=th, alpha=al)
    r['perfect'] = C.perfect(th, al)['G'].tolist()
    r['cliff'] = C.model_G(th, al, 'local', order=0)['G'].tolist()
    r['local'] = C.model_G(th, al, 'local', order=1)['G'].tolist()
    r['engine'] = E.ginf(th, al, **KW)['G'].tolist()
    res[pid] = r
    print(pid, al, np.round(th, 2), '\n  perfect', np.array(r['perfect']), '\n  cliff  ', np.array(r['cliff']),
          '\n  local  ', np.array(r['local']), '\n  engine ', np.array(r['engine']), flush=True)
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    old.update(res); json.dump(old, open(OUT, 'w'), indent=1)
