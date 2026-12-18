"""E36 limB: merge runs/e36_field/limB/ginf_points_*.json into ginf_points.json; points with p <= 0 are filled with the
closed form (e36_limB_engine.ginf_p0); tsweep ids reuse the traj point with the identical theta (G_inf is T-free)."""
import os, json, glob, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e36_limB_engine as E
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs', 'e36_field')
tp = json.load(open(os.path.join(D, 'sim', 'test_points.json')))
res = {}
for p in sorted(glob.glob(os.path.join(D, 'limB', 'ginf_points_*.json'))):
    for k, v in json.load(open(p)).items():
        if k not in res or ('G' in v and 'G' not in res[k]):
            res[k] = v
for pt in tp['traj'] + tp['random']:
    if pt['theta'][0] <= 0 and 'G' not in res.get(pt['id'], {}):
        r = E.ginf_p0(pt['theta'], pt['alpha'])
        res[pt['id']] = dict(id=pt['id'], alpha=pt['alpha'], theta=pt['theta'], T='inf', G=r['G'].tolist(), L=r['L'],
                             method='p<=0 closed form (e36_limB_engine.ginf_p0)')
for pt in tp['tsweep']:
    for k, v in list(res.items()):
        if k.startswith('traj') and v['alpha'] == pt['alpha'] and np.allclose(v['theta'], pt['theta'], rtol=0, atol=1e-12):
            d = dict(v); d['id'] = pt['id']; d['note'] = f'same theta as {k}; G_inf is T-independent'
            res[pt['id']] = d
            break
json.dump(res, open(os.path.join(D, 'limB', 'ginf_points.json'), 'w'), indent=1)
print(len(res), 'points;', sum('G' in v for v in res.values()), 'with G')
