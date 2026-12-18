"""
Check for middle_lemma2_proof.pdf (CPU, seconds). Layer 1 only.
(1) On the straight line theta_SD(k) (p = |a1| = eta*(k-1)) and on Adam's own theta after k steps,
    the average layer-1 weight on the state (the last signal token before the query), split by the
    number n of noise tokens between that state and the query. Scored window [50,100), 3000 train sequences.
(2) The worked example of the PDF: the toy sequence, exact weights at p = |a1| = 1.
"""
import math, os, sys, json
import numpy as np, torch
torch.set_num_threads(4)
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src'))
import five as M
eta = 1 / M.SQ
out = {}

def mass_by_run(th, x):
    with torch.no_grad():
        _, P = M.forward(torch.tensor(th, dtype=torch.float32), x, parts=True)
    r = P['r'][:, M.TS:]
    ps = M.prev_signal(x)[:, M.TS:]
    # n = noise tokens strictly between the state and the query = run length ending at i-1
    rl = M.run_length(x)
    n = torch.zeros_like(rl); n[:, 1:] = rl[:, :-1]; n = n[:, M.TS:]
    ok = ps >= 0
    m = r.gather(-1, ps.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    res = {}
    for lab, sel in (('0', n == 0), ('1', n == 1), ('2', n == 2), ('>=3', n >= 3)):
        s = sel & ok
        res[lab] = (float(m[s].mean()) if s.any() else None, float(s.float().mean()))
    return res

for a in (0.2, 0.6, 0.9):
    x = M.load(a, 'train')['x'][:3000]
    TH = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta']
    out[str(a)] = {}
    for k in (3, 6, 10, 15, 20, 40):
        th_sd = [eta * (k - 1), -eta * (k - 1), -eta * k, eta * k, eta * k]
        line = mass_by_run(th_sd, x); gd = mass_by_run(TH[k].tolist(), x)
        out[str(a)][k] = dict(line=line, gd=gd, H_gd=1 + abs(TH[k, 1]) / TH[k, 0])
        print(f'alpha={a} k={k:>2}  line: ' + '  '.join(f'n={l}:{v[0]:.3f}' for l, v in line.items())
              + '  | Adam: ' + '  '.join(f'n={l}:{v[0]:.3f}' for l, v in gd.items())
              + f'  | share of positions: ' + '  '.join(f'{l}:{v[1]:.3f}' for l, v in line.items()), flush=True)

# worked example: tokens  pos0..pos5 = 2, 1, 5, 3, 6, 7 ; query i = 6 (a 7th position) etc.
seq = [2, 1, 5, 3, 6, 7, 0]
p = 1.0; a1 = -1.0
for i in range(1, len(seq)):
    sc = [-p * (i - j) + a1 * (seq[j] >= 4) for j in range(i)]
    w = np.exp(sc - np.max(sc)); w = w / w.sum()
    print('query', i, 'scores', [round(s, 3) for s in sc], 'weights', [round(v, 4) for v in w])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'middle_lemma2_check.json'), 'w'), indent=1)
