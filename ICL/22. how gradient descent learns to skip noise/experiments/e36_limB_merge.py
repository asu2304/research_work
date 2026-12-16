"""E36 limB: merge ginf_points_{traj,random}.json into runs/e36_field/limB/ginf_points.json; tsweep ids reuse the
traj point with the identical theta (G_inf does not depend on T)."""
import os, json
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs', 'e36_field')
tp = json.load(open(os.path.join(D, 'sim', 'test_points.json')))
res = {}
for f in ('traj', 'random'):
    p = os.path.join(D, 'limB', f'ginf_points_{f}.json')
    if os.path.exists(p):
        res.update(json.load(open(p)))
for pt in tp['tsweep']:
    for k, v in list(res.items()):
        if k.startswith('traj') and v['alpha'] == pt['alpha'] and np.allclose(v['theta'], pt['theta'], rtol=0, atol=1e-12):
            d = dict(v); d['id'] = pt['id']; d['note'] = f'same theta as {k}; G_inf is T-independent'
            res[pt['id']] = d
            break
json.dump(res, open(os.path.join(D, 'limB', 'ginf_points.json'), 'w'), indent=1)
print(len(res), 'points;', sum('G' in v for v in res.values()), 'with G')
