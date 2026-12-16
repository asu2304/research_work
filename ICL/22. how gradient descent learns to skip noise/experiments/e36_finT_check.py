"""E36 finT: quick theory-vs-simulation check at named test points.
usage: python e36_finT_check.py ID [ID ...] [--opt key=val ...]"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e36_finT_core as C   # noqa: E402

F22 = os.path.abspath(os.path.join(HERE, '..'))
SIM = os.path.join(F22, 'runs', 'e36_field', 'sim')


def points():
    P = json.load(open(os.path.join(SIM, 'test_points.json')))
    return {pt['id']: pt for g in ('traj', 'random', 'tsweep') for pt in P[g]}


def run(pid, opts=None, verbose=False, orbits=None):
    pt = points()[pid]
    T = pt['T']
    t0 = time.time()
    res, counts = C.gT(pt['theta'], pt['alpha'], T, opts, orbits=orbits, verbose=verbose)
    ilo = T // 2
    idx = sorted(res)
    w = counts[idx] / counts[idx].sum()
    g = sum(wi * res[o]['g'][ilo:T].mean(0) for wi, o in zip(w, idx))
    L = sum(wi * res[o]['loss'][ilo:T].mean() for wi, o in zip(w, idx))
    return dict(g=g, loss=L, sec=time.time() - t0, res=res)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    opts = {}
    for a in sys.argv[1:]:
        if a.startswith('--opt'):
            k, v = a.split('=', 1)[0][6:], a.split('=', 1)[1]
            opts[k] = float(v) if '.' in v or 'e' in v else int(v)
    R = json.load(open(os.path.join(SIM, 'results.json')))
    for pid in args:
        r = run(pid, opts)
        s = R.get(pid)
        print(f"{pid}  ({r['sec']:.0f}s)  loss th {r['loss']:.5f}" + (f"  sim {s['loss']:.5f}({s['loss_se']:.0e})" if s else ''))
        for k, n in enumerate(C.NAMES):
            line = f"   {n:3s} th {r['g'][k]:+.4e}"
            if s:
                z = (r['g'][k] - s['mean'][k]) / max(s['se'][k], 1e-30)
                line += f"  sim {s['mean'][k]:+.4e}({s['se'][k]:.1e})  z={z:+7.1f}  rel={(r['g'][k]-s['mean'][k])/max(abs(s['mean'][k]),1e-30):+.3f}"
            print(line)
        sys.stdout.flush()
