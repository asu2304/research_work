"""E36 limB: G_inf at every shared test point (runs/e36_field/sim/test_points.json) -> runs/e36_field/limB/ginf_points.json
Two refinement levels per point (coarse, fine); 'G' = fine, 'G_refine_diff' = fine - coarse (numerical error estimate).
Per-orbit G (66 orbits, fine level) saved in ginf_orbits.npz.   usage: python e36_limB_run.py [filter-substring]"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e36_limB_engine as E
F22 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUTD = os.path.join(F22, 'runs', 'e36_field', 'limB')
OUT = os.path.join(OUTD, 'ginf_points.json')
tp = json.load(open(os.path.join(F22, 'runs', 'e36_field', 'sim', 'test_points.json')))
flt = sys.argv[1] if len(sys.argv) > 1 else ''
LEVELS = [dict(eps=1e-5, hA=1e-3, hC=1e-3), dict(eps=1e-6, hA=1e-4, hC=1e-4)]
OUT = OUT.replace('.json', f'_{flt}.json') if flt else OUT
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
orb = dict(np.load(os.path.join(OUTD, f'ginf_orbits_{flt}.npz'))) if os.path.exists(os.path.join(OUTD, f'ginf_orbits_{flt}.npz')) else {}
pts = sorted(tp['traj'] + tp['random'] + tp['tsweep'], key=lambda q: -q['theta'][0])
cache = {}
for pt in pts:
    if flt not in pt['id'] or pt['id'] in res:
        continue
    key = (pt['alpha'], tuple(np.round(pt['theta'], 12)))
    if 0 < pt['theta'][0] < 0.2:
        res[pt['id']] = dict(id=pt['id'], alpha=pt['alpha'], theta=pt['theta'], status='skipped: 0 < p < 0.2 '
                             '(lambda > 0.82, tree too large; limit nearly degenerate, see p0 check)')
        json.dump(res, open(OUT + '.tmp', 'w'), indent=1); os.replace(OUT + '.tmp', OUT); continue
    if key not in cache:
        t0 = time.time(); outs = []
        levels = LEVELS if pt['theta'][0] >= 1.2 else [LEVELS[0], dict(eps=3e-6, hA=3e-4, hC=3e-4)]
        for lv in levels:
            try:
                outs.append((lv, E.ginf(pt['theta'], pt['alpha'], per_orbit=True, bound=True, **lv)))
            except RuntimeError as e:
                print(pt['id'], lv, 'FAIL', e, flush=True)
        cache[key] = (outs, time.time() - t0)
    outs, sec = cache[key]
    if not outs:
        res[pt['id']] = dict(id=pt['id'], alpha=pt['alpha'], theta=pt['theta'], status='failed'); continue
    lv, r = outs[-1]
    d = dict(id=pt['id'], alpha=pt['alpha'], theta=pt['theta'], T='inf', G=r['G'].tolist(), L=r['L'],
             level=lv, n_ctx_max=r['n_ctx_max'], err_L_bound_firstorder=r['err_L_bound'], rad_max=r['rad_max'],
             seconds=sec, method='limB signal-relative backward tree (e36_limB_engine.ginf)')
    if len(outs) == 2:
        d['G_refine_diff'] = (outs[1][1]['G'] - outs[0][1]['G']).tolist()
        d['L_refine_diff'] = outs[1][1]['L'] - outs[0][1]['L']
    if pt['theta'][0] <= 0:
        d['method'] = 'p<=0 closed form (e36_limB_engine.ginf_p0)'; d.pop('G_refine_diff', None)
    res[pt['id']] = d
    if 'G_orbit' in r:
        orb[pt['id']] = r['G_orbit']
    print(pt['id'], np.array2string(np.array(d['G']), precision=7), 'diff', d.get('G_refine_diff'), '%.0fs' % sec, flush=True)
    json.dump(res, open(OUT + '.tmp', 'w'), indent=1); os.replace(OUT + '.tmp', OUT)
    np.savez(os.path.join(OUTD, f'ginf_orbits_{flt}.npz'), **orb)
