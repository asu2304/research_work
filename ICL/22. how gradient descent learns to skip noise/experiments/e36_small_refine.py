"""
E36 small -- refinements of the early-training estimate at trajectory points (cached per point):
  e2     : engine 2 at (p, 0, a2, 0, 0)  -- G and the cheap H entries EXACT in (p, a2) (MJ = 3 series in n)
  second : third derivatives T_{i x y} (i in p, a1; x, y in a1, b2, c2) at (p, 0, 0, 0, 0)

Usage:  python e36_small_refine.py e2 ALPHA STEP [STEP ...]
        python e36_small_refine.py second ALPHA STEP [STEP ...]
Cache:  runs/e36_field/small/{e2,second}/<id>.npz
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e36_small_points as SPT

OUT = SPT.OUT


def point(alpha, step):
    for q in SPT.traj_points(1000):
        if abs(q['alpha'] - alpha) < 1e-9 and q['step'] == step:
            return q
    raise KeyError((alpha, step))


def path(kind, pid):
    return os.path.join(OUT, kind, pid + '.npz')


if __name__ == '__main__':
    kind, alpha = sys.argv[1], float(sys.argv[2])
    import e36_small_engine as E
    import e36_small_engine2 as E2
    reps, sizes = E.orbits()
    for st in sys.argv[3:]:
        q = point(alpha, int(st))
        f = path(kind, q['id'])
        if os.path.exists(f):
            continue
        os.makedirs(os.path.dirname(f), exist_ok=True)
        th = np.array(q['theta'])
        p = round(float(th[0]), 6)
        t0 = time.time()
        if kind == 'e2':
            r = E2.run(p, float(th[2]), alpha, tables=reps, cheap=True, MJ=3)
            np.savez(f, G=r['G'], H=r['H'], trunc_G=r['trunc_G'], trunc_H=r['trunc_H'], sizes=sizes, p=p,
                     a2=float(th[2]), alpha=alpha)
        else:
            r = E2.run(p, 0.0, alpha, tables=reps, cheap='second', MJ=0)
            names = sorted(r['T'])
            np.savez(f, T=np.stack([r['T'][e] for e in names]), names=np.array(names), sizes=sizes, p=p, alpha=alpha)
        print(f'{kind} {q["id"]} done in {time.time() - t0:.0f}s', flush=True)
