"""Lemma-5 numbers: (a) e22f exceptions with c2*_0 and excess; (b) along Adam training, steps with c2>c2*_0 that
also violate the refined aggregate threshold c2*gbar < c2*_0 - ln(2)/2 (lemma 5)."""
import json, math, os, sys
import numpy as np, torch
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src')); import five as M
torch.set_num_threads(4); torch.set_default_dtype(torch.float64); dev = torch.device('cpu')
K = json.load(open(os.path.join(F22, 'runs', 'e9_kappa_theory.json')))['kappa']
cs = lambda a, b2: b2 / 2 + 0.5 * math.log((1 - a) / a) + K
d = json.load(open(os.path.join(F22, 'runs', 'e22f_rule_localised.json')))
for a in ('0.2', '0.4'):
    for e in d[a]['exceptions_below_balance']:
        p, a1, a2, b2, c2, edge = e
        print(f"[a] alpha={a} p={p} a1={a1} a2={a2} b2={b2} c2={c2} c2*0={cs(float(a), b2):.2f} H={1+abs(a1)/p:.2f} edge={edge}")
for a in (0.2, 0.4, 0.6, 0.8, 0.9, 0.99):
    TH = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta']
    x = M.load(a, 'test')['x'][:200].to(dev); noise = (x >= M.VS).double()
    D = -M.dist(M.T, dev).double().unsqueeze(0) ; mask = M.causal_mask(M.T, dev).double()
    n = nf = 0; worst = []
    for k in range(2, 1001, 3):
        p, a1, a2, b2, c2 = [float(v) for v in TH[k]]
        c = cs(a, b2)
        if c2 <= c: continue
        A1 = torch.softmax(p * D + mask + a1 * noise.unsqueeze(1), -1)
        m = (A1 * noise.unsqueeze(1)).sum(-1)[:, 1:]; w = m * (1 - m)
        gbar = float((w * (1 - m)).sum() / w.sum())
        n += 1
        if c2 * gbar >= c - 0.5 * math.log(2): nf += 1; worst.append(k)
    print(f"[b] alpha={a}: steps(every 3rd) above balance {n}; violating refined threshold {nf}; those steps: {worst[:12]}{'...' if len(worst)>12 else ''} (last {worst[-1] if worst else None})")
