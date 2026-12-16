"""E36 sim: print the results table (mean +- s.e.) and compare traj points with runs/main 'grad'.
z_main = (grad_main - sim) / sqrt(se_sim^2 + se_main^2), se_main = TOTAL per-seq sd (within+between tables, from
the per-table sums) / sqrt(25000): runs/main is one unstratified 25k draw."""
import json, os, math
import numpy as np
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
R = json.load(open(os.path.join(F22, 'runs/e36_field/sim/results.json')))
P = json.load(open(os.path.join(F22, 'runs/e36_field/sim/test_points.json')))
order = [p['id'] for g in ('traj', 'random', 'tsweep') for p in P[g]]
lines = ['| id | alpha | T | N | theta (p,a1,a2,b2,c2) | ' + ' | '.join(f'dL/d{n}' for n in P['order']) + ' | max abs z vs main |',
         '|' + '---|' * 11]
zs = []
for pid in order:
    if pid not in R: continue
    r = R[pid]
    cells = [f"{m:+.4e} ± {s:.1e}" for m, s in zip(r['mean'], r['se'])]
    zc = ''
    if r.get('grad_main') is not None:
        z_ = np.load(os.path.join(F22, f'runs/e36_field/sim/pertable_{pid}.npz'))
        n = z_['cnt'].sum(); sd = np.sqrt(np.maximum(z_['sg2'].sum(0) / n - (z_['sg'].sum(0) / n) ** 2, 0))
        sem = sd / math.sqrt(25000)
        z = (np.array(r['grad_main']) - np.array(r['mean'])) / np.sqrt(np.array(r['se'])**2 + sem**2 + 1e-300)
        z[(np.array(r['se']) == 0) & (np.abs(np.array(r['grad_main'])) < 1e-12)] = 0
        zs.append(z); zc = f"{np.abs(z).max():.2f}"
    th = ','.join(f'{v:.3g}' for v in r['theta'])
    lines.append(f"| {pid} | {r['alpha']} | {r['T']} | {r['N']} | {th} | " + ' | '.join(cells) + f" | {zc} |")
print('\n'.join(lines))
if zs:
    Z = np.array(zs)
    print(f'\n# traj vs runs/main grad: {Z.size} components, rms z = {np.sqrt((Z**2).mean()):.3f}, '
          f'max |z| = {np.abs(Z).max():.2f}, frac |z|>3 = {(np.abs(Z)>3).mean():.3f}')
