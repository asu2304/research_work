"""
Checks quoted in middle_lemma{1..4}_proof.pdf (CPU only; reads existing files, trains nothing).

Part A (seconds): from GD's (Adam's) own saved run runs/main/traj_x_*.npz, for all 19 alpha:
  - the per-step move of every coordinate in units of eta = 1/sqrt(108) logits,
  - the horizon H = 1 + |a1|/p at chosen steps,
  - the first step k >= 2 at which each coordinate's descent direction -g disagrees with its start sign.
Part B (~5 min per alpha): the same straight-line walk as experiments/e20_middle_sign_descent.py
  (theta_SD(k) = eta*(k-1, -(k-1), -k, k, k), first 6000 training sequences), for the alphas that
  e20 did NOT cover, plus alpha = 0.6 again as a reproducibility check of e20.
Output: middle_lemmas_check.json (same folder).
"""
import json, math, os, sys, time
import numpy as np, torch
torch.set_num_threads(4)
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src'))
import five as M

eta = 1 / M.SQ
ALL = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 1.0]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'middle_lemmas_check.json')
res = dict(partA={}, partB={})
if os.path.exists(OUT):   # resume: keep part-B alphas already computed
    res['partB'] = json.load(open(OUT)).get('partB', {})

def start_signs(a):
    s = np.array([1, -1, -1, 1, 1], float)
    if a >= 1: s[1] = s[2] = 0
    return s

# ---------------- part A
for a in ALL:
    d = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))
    TH, G = d['theta'], d['grad']
    s = start_signs(a)
    rate = (np.diff(TH, axis=0) / eta)[:40]
    first = {}
    for idx, n in enumerate(M.NAMES):
        if s[idx] == 0: first[n] = None; continue
        bad = [k for k in range(2, 200) if np.sign(-G[k, idx]) != s[idx]]
        first[n] = bad[0] if bad else None
    H = {int(k): (1 + abs(TH[k, 1]) / TH[k, 0]) if (TH[k, 0] > 0 and a < 1) else None
         for k in (5, 10, 15, 20, 25, 30, 50, 100, 200, 500, 1000)}
    res['partA'][M.afmt(a)] = dict(
        sign_g0=np.sign(-G[0]).tolist(), sign_g1=np.sign(-G[1]).tolist(),
        g0=(-G[0]).tolist(), g1=(-G[1]).tolist(),
        rate_steps1to40=rate.tolist(), first_sign_change_gd=first, H=H,
        theta_steps=TH[:41].tolist(), theta_k=[TH[k].tolist() for k in (50, 100, 200, 500, 1000)])
    print('A', a, first, flush=True)
json.dump(res, open(OUT, 'w'), indent=1)

# ---------------- part B
K = 40
todo = [a for a in ALL if a not in (0.2, 0.4, 0.8, 0.9, 1.0)]   # 0.6 is recomputed as a check
for a in todo:
    if M.afmt(a) in res['partB']:
        print('B', a, 'already done', flush=True); continue
    t0 = time.time()
    tr = M.load(a, 'train'); x, y = tr['x'][:6000], tr['y'][:6000]
    xs = x[:, M.TS:]; ws = (xs < M.VS).float(); N = float(xs.numel())
    ps = M.prev_signal(x)[:, M.TS:]
    s = start_signs(a)
    first = {n: None for n in M.NAMES}; flip = None; mass_at = None; rows = []
    for k in range(2, K + 1):
        th0 = eta * np.array([s[0] * (k - 1), s[1] * (k - 1), s[2] * k, s[3] * k, s[4] * k])
        th = torch.tensor(th0, dtype=torch.float32, requires_grad=True)
        g, = torch.autograd.grad(M.ce(th, x, y, a, chunk=1000), th); g = g.numpy()
        Ls = M.ce(th, x, y, a, weights=ws, chunk=1000) * (float(ws.sum()) / N)
        gs, = torch.autograd.grad(Ls, th)
        with torch.no_grad():
            _, P = M.forward(th.detach(), x, parts=True)
            r = P['r'][:, M.TS:]; ok = ps >= 0
            mass = float(r.gather(-1, ps.clamp_min(0).unsqueeze(-1)).squeeze(-1)[ok].mean())
        for idx, n in enumerate(M.NAMES):
            if s[idx] != 0 and first[n] is None and np.sign(-g[idx]) != s[idx]:
                first[n] = k
        if flip is None and -float(gs[4]) < 0:
            flip, mass_at = k, mass
        rows.append(dict(k=k, neg_grad=(-g).tolist(), c2_signal_pull=-float(gs[4]), state_mass=mass))
    res['partB'][M.afmt(a)] = dict(predicted_first_sign_change=first, predicted_c2_signal_flip=flip,
                                   state_mass_at_flip=mass_at, rows=rows)
    json.dump(res, open(OUT, 'w'), indent=1)
    print('B', a, first, 'c2 post-signal flip', flip, mass_at, f'({time.time()-t0:.0f}s)', flush=True)
print('done')
