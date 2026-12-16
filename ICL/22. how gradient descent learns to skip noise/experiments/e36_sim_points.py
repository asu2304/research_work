"""E36 sim: write the shared test points runs/e36_field/sim/test_points.json"""
import json, os
import numpy as np
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
OUT = os.path.join(F22, 'runs/e36_field/sim/test_points.json')
NAMES = ['p', 'a1', 'a2', 'b2', 'c2']
pts = {'order': NAMES, 'note': 'theta in LOGITS (p,a1,a2,b2,c2). traj: runs/main/traj_x_{a}.npz theta[step]; '
       'grad_main = stored dataset gradient grad[step] (25k-seq fixed train set, T=100; null at step 1000 which has no stored grad).',
       'traj': [], 'tsweep': [], 'random': []}
traj = {}
for a in (0.2, 0.4, 0.6, 0.8, 1.0):
    d = np.load(os.path.join(F22, f'runs/main/traj_x_{a}.npz'))
    traj[a] = d
    for s in (0, 1, 2, 5, 10, 20, 50, 100, 300, 1000):
        g = d['grad'][s].tolist() if s < len(d['grad']) else None
        pts['traj'].append(dict(id=f'traj_a{a}_s{s}', alpha=a, step=s, T=100,
                                theta=[float(v) for v in d['theta'][s]], grad_main=g,
                                train_main=float(d['train'][s]), test_main=float(d['test'][s])))
for a in (0.6, 0.8):
    for s in (20, 100, 1000):
        for T in (100, 200, 400, 800, 1600):
            pts['tsweep'].append(dict(id=f'tsweep_a{a}_s{s}_T{T}', alpha=a, step=s, T=T,
                                      theta=[float(v) for v in traj[a]['theta'][s]]))
rng = np.random.default_rng(0)
lo = np.array([0.3, -25, -6, 0, -1]); hi = np.array([6, 0, 0, 12, 7])
for k in range(20):
    th = lo + (hi - lo) * rng.random(5)
    a = float(rng.choice([0.4, 0.6, 0.8]))
    pts['random'].append(dict(id=f'random_{k:02d}', alpha=a, T=100, theta=[float(v) for v in th]))
json.dump(pts, open(OUT, 'w'), indent=1)
print(len(pts['traj']), len(pts['tsweep']), len(pts['random']), '->', OUT)
