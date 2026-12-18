"""
Compare full-model GD with five-number GD at per-number rates eta/N_k, for three choices of N:
  measured  N = medians of metric.json            (../../runs/five_sgd_lr30_precond, existing)
  derived   N = (c(alpha) T^2, 2/(|pi|^2+1/|I|), 2/(|pi|^2+1/|I|+alpha/4), 3, 3)   (runs_derived, this folder)
  proj      as derived but N_p = ||Ebar_p||^2 = 2,041,462.5 (projection read-off)       (runs_proj, this folder)
Reports train CE at steps 500/1000/2000/3000, the five numbers at 3000, and the onset of p
(first step with p >= 0.5 * p(3000) of full GD). For full GD, p is also given under the projection read-off.
usage: python compare_runs.py
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); AVS = os.path.dirname(os.path.dirname(HERE))
ex = json.load(open(os.path.join(HERE, 'extra_check.json')))
runs = dict(full=os.path.join(AVS, 'runs', 'full_sgd_lr30'),
            adam_full=os.path.join(AVS, 'runs', 'full_adam_lr1'),
            measured=os.path.join(AVS, 'runs', 'five_sgd_lr30_precond'),
            derived=os.path.join(HERE, 'runs_derived', 'five_sgd_lr30_precond'),
            proj=os.path.join(HERE, 'runs_proj', 'five_sgd_lr30_precond'))
out = {}
for a in ('0.6', '0.8'):
    pf = np.load(os.path.join(runs['full'], f'traj_x_{a}.npz'))['theta'][:, 0]
    half = 0.5 * pf[-1]
    for name, d in runs.items():
        f = os.path.join(d, f'traj_x_{a}.npz')
        if not os.path.exists(f):
            continue
        z = np.load(f); th, tr = z['theta'], z['train']
        on = np.argmax(th[:, 0] >= half) if (th[:, 0] >= half).any() else -1
        r = dict(ce={s: float(tr[s]) for s in (500, 1000, 2000, 3000)}, theta=np.round(th[-1], 3).tolist(),
                 p_onset=int(on), N=z['N'].tolist() if 'N' in z.files else [])
        out[f'{name}_{a}'] = r
        print(f'a={a} {name:9s} CE', ' '.join(f'{r["ce"][s]:.4f}' for s in (500, 1000, 2000, 3000)),
              '| theta3000', r['theta'], '| p onset', on)
    print(f'a={a} full GD p (projection read-off) at 3000: {ex[a][-1]["p_proj"]:.4f}')
json.dump(out, open(os.path.join(HERE, 'compare_runs.json'), 'w'), indent=1)
