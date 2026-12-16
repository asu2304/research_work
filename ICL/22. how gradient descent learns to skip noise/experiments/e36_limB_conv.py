"""E36 limB: refinement study of the engine (EPS, H_A, H_C halved/decreased) at a few points; timing."""
import sys, time, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e36_limB_engine as E
pts = [([2.315, -7.862, -3.074, 6.941, 4.098], 0.6),
       ([1.692, -1.75, -1.627, 1.978, 1.885], 0.6),
       ([0.862, -15.336, -4.688, 4.772, 3.177], 0.2),
       ([0.3, -3.0, -2.0, 6.0, 3.0], 0.6)]
which = [int(a) for a in sys.argv[1].split(',')] if len(sys.argv) > 1 else range(len(pts))
settings = [dict(eps=1e-5, hA=1e-3, hC=1e-3), dict(eps=1e-6, hA=1e-4, hC=1e-4), dict(eps=1e-7, hA=1e-5, hC=1e-5),
            ]
for k in which:
    th, al = pts[k]
    for st in settings:
        t0 = time.time()
        try:
            r = E.ginf(th, al, bound=True, **st)
        except RuntimeError as e:
            print(k, st, 'FAIL', e); continue
        print(k, st, 'L=%.8f' % r['L'], 'G=', np.array2string(r['G'], precision=7), 'nctx=%d/%.0f' % (r['n_ctx_max'], r['n_ctx_mean']),
              'bndL=%.1e radmax=%.1e' % (r['err_L_bound'], r['rad_max']), '%.1fs' % (time.time() - t0), flush=True)
