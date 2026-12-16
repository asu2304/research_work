"""
E36 limA -- G_inf at every shared test point (runs/e36_field/sim/test_points.json) -> runs/e36_field/limA/ginf_points.json

For each distinct theta: G_inf at a base resolution and at a finer one (grid h/2, budget x2, tol/10); the finer value
is reported and |fine - base| is the truncation-error estimate. p <= 0 points get the p -> 0 limit (only a2 moves).
usage:  python e36_limA_points.py [--worker k --nworkers n] [subset-prefix ...]     (each worker: 1 thread)
        python e36_limA_points.py --merge        (combine the per-worker files into ginf_points.json)
"""
import json, os, sys, time
import numpy as np
from e36_limA_core import ginf, NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
E36 = os.path.join(HERE, '..', 'runs', 'e36_field')
OUT = os.path.join(E36, 'limA', 'ginf_points.json')
BASE = dict(h=0.02, hr=0.02, budget=1500, key_budget=1500, tol=1e-6)
FINE = dict(h=0.01, hr=0.01, budget=3000, key_budget=4000, tol=1e-7)


def merge():
    import glob
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for f in sorted(glob.glob(OUT.replace('.json', '_part*.json'))):
        out.update(json.load(open(f)))
    json.dump(out, open(OUT + '.tmp', 'w'), indent=1)
    os.replace(OUT + '.tmp', OUT)
    print('merged', len(out), 'points')


def main(prefixes, worker=0, nworkers=1):
    global OUT
    tp = json.load(open(os.path.join(E36, 'sim', 'test_points.json')))
    pts = tp['traj'] + tp['tsweep'] + tp['random']
    if prefixes:
        pts = [q for q in pts if any(q['id'].startswith(s) for s in prefixes)]
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    keys = sorted({(q['alpha'], tuple(np.round(q['theta'], 10))) for q in pts}, key=lambda k: (k[1][0], k))
    mine = set(keys[worker::nworkers])
    pts = [q for q in pts if (q['alpha'], tuple(np.round(q['theta'], 10))) in mine and q['id'] not in done]
    if nworkers > 1:
        OUT = OUT.replace('.json', f'_part{worker}.json')
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    cache = {}
    for q in pts:
        if q['id'] in out:
            continue
        key = (q['alpha'], tuple(np.round(q['theta'], 10)))
        if key not in cache:
            th = np.array(q['theta'], float)
            t0 = time.time()
            if th[0] <= 0:
                o = ginf(th, q['alpha'])
                rec = dict(G=o['G'].tolist(), err=[0.0] * 5, L=o['L'], L_err=0.0, regime='p<=0: p->0 limit')
            else:
                b = ginf(th, q['alpha'], **BASE)
                f = ginf(th, q['alpha'], **FINE)
                rec = dict(G=f['G'].tolist(), err=np.abs(f['G'] - b['G']).tolist(), L=f['L'],
                           L_err=abs(f['L'] - b['L']), G_base=b['G'].tolist(), regime='p>0')
            rec['seconds'] = time.time() - t0
            cache[key] = rec
        rec = dict(cache[key]); rec.update(id=q['id'], alpha=q['alpha'], theta=q['theta'], T_point=q['T'], order=list(NAMES))
        out[q['id']] = rec
        json.dump(out, open(OUT + '.tmp', 'w'), indent=1)
        os.replace(OUT + '.tmp', OUT)
        print(q['id'], np.array2string(np.array(rec['G']), precision=6), 'err', np.array2string(np.array(rec['err']), precision=1),
              f"{rec['seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if '--merge' in a:
        merge(); sys.exit()
    w = n = None
    if '--worker' in a:
        i = a.index('--worker'); w = int(a[i + 1]); del a[i:i + 2]
    if '--nworkers' in a:
        i = a.index('--nworkers'); n = int(a[i + 1]); del a[i:i + 2]
    main(a, w or 0, n or 1)
