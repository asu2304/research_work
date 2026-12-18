"""
Follow-up checks for veto_persistence_lemma*_proof (CPU, float64). Companion of veto_persistence_checks.py.
 [2b] exact reduction dL/da1 = sum m(1-m) Gamma at three points; rtilde computed directly as the
      signal-only softmax (the first script divided by a gain that underflows to 0 at the alpha=0.4 point -> nan)
 [6]  finite-T (T=100) balance of c2, layer 1 exact, noise vetoed (a2=-30): -dL/dc2 on a grid of c2
 [5b] the Adam steps where c2*gbar >= c2*_0: step, p, a1, H, layer-1 split on the last signal
"""
import json, math, os, sys
import numpy as np, torch
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src'))
import five as M

torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)
dev = torch.device('cpu')
KAPPA = json.load(open(os.path.join(F22, 'runs', 'e9_kappa_theory.json')))['kappa']


def c2star0(a, b2):
    return b2 / 2 + 0.5 * math.log((1 - a) / a) + KAPPA


def l1_scores(p, x):
    Tn = x.shape[1]
    return -p * M.dist(Tn, dev).double().unsqueeze(0) + M.causal_mask(Tn, dev).double()


def loss2(rs_q, rs_k, x, y, a2, b2, c2, alpha):
    Tn = x.shape[1]
    oh = torch.nn.functional.one_hot(x, M.V).double(); noise = (x >= M.VS).double()
    s2 = a2 * noise.unsqueeze(1) + b2 * (oh[..., :M.VS] @ rs_k.transpose(1, 2)) + c2 * (rs_q @ rs_k.transpose(1, 2))
    A2 = torch.softmax(s2 + M.causal_mask(Tn, dev).double(), -1)
    f = A2 @ oh
    b = M.readout_bias(alpha, dev).double()
    q = (f + b) / (f + b).sum(-1, keepdim=True)
    return -torch.log(q.gather(-1, y.unsqueeze(-1)).squeeze(-1))[:, M.TS:].mean()


out = {}
for name, a, th in (('GD step 1000, alpha=0.6', 0.6, None), ('random point, alpha=0.4', 0.4, [3.1, -7.3, -2.2, 6.5, 4.4]),
                    ('random point, alpha=0.8', 0.8, [1.2, -2.5, -6.0, 9.0, 2.0])):
    if th is None:
        th = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta'][1000].tolist()
    tr = M.load(a, 'test'); x = tr['x'][:400].to(dev); y = tr['y'][:400].to(dev)
    p, a1, a2, b2, c2 = th
    oh = torch.nn.functional.one_hot(x, M.V).double(); noise = (x >= M.VS).double()
    a1t = torch.tensor(a1, requires_grad=True)
    A1 = torch.softmax(l1_scores(p, x) + a1t * noise.unsqueeze(1), -1)
    r = A1 @ oh
    L = loss2(r[..., :M.VS], r[..., :M.VS], x, y, a2, b2, c2, a)
    dLda1, = torch.autograd.grad(L, a1t)
    with torch.no_grad():
        A1 = torch.softmax(l1_scores(p, x) + a1 * noise.unsqueeze(1), -1)
        m = (A1 * noise.unsqueeze(1)).sum(-1)
        sig_s = l1_scores(p, x) + torch.where(noise.unsqueeze(1) > 0, float('-inf'), 0.0)
        has = torch.isfinite(sig_s).any(-1, keepdim=True)
        W = torch.softmax(torch.where(has, sig_s, torch.zeros_like(sig_s)), -1)
        rt = (torch.where(has, W, torch.zeros_like(W)) @ oh)[..., :M.VS]
    g = (1 - m).clone().requires_grad_(True)
    L2 = loss2(g.unsqueeze(-1) * rt, g.unsqueeze(-1) * rt, x, y, a2, b2, c2, a)
    dLdg, = torch.autograd.grad(L2, g)
    rhs = float((m * (1 - m) * (-dLdg)).sum())
    out.setdefault('reduction', []).append(dict(point=name, theta=th, dL_da1=float(dLda1), rhs=rhs, loss_diff=float(L - L2)))
    print(f"[2b] {name}: dL/da1 = {float(dLda1):+.10e}   sum_j m(1-m)Gamma_j = {rhs:+.10e}   rel.diff "
          f"{abs(float(dLda1)-rhs)/abs(rhs):.1e}   (loss real - gain form {float(L-L2):.1e})", flush=True)

for a in (0.6, 0.8):
    tr = M.load(a, 'test'); x = tr['x'][:1500].to(dev); y = tr['y'][:1500].to(dev)
    b2 = float(np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta'][1000][3])
    cs = c2star0(a, b2)
    pr = M.perfect_r(x).double()[..., :M.VS]
    rows = []
    for c2 in np.arange(3.0, 8.01, 0.25):
        c = torch.tensor(float(c2), requires_grad=True)
        L = loss2(pr, pr, x, y, -30.0, b2, c, a)
        g, = torch.autograd.grad(L, c)
        rows.append((float(c2), -float(g)))
    cross = [0.5 * (rows[k][0] + rows[k + 1][0]) for k in range(len(rows) - 1) if rows[k][1] > 0 >= rows[k + 1][1]]
    out.setdefault('finiteT_balance', {})[str(a)] = dict(b2=b2, c2star0=cs, grid=rows, crossing=cross)
    print(f"[6] alpha={a} b2={b2:.2f}: asymptotic c2*_0 = {cs:.2f};  T=100 (layer 1 exact, a2=-30) -dL/dc2 changes sign at c2 ~ {cross}",
          flush=True)

for a in (0.8, 0.9, 0.99):
    TH = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta']
    tr = M.load(a, 'test'); x = tr['x'][:200].to(dev)
    noise = (x >= M.VS).double()
    lastb = M.prev_signal(x)
    bad = []
    for k in range(2, 1001, 3):
        p, a1, a2, b2, c2 = [float(v) for v in TH[k]]
        cs = c2star0(a, b2)
        if c2 <= cs:
            continue
        with torch.no_grad():
            A1 = torch.softmax(l1_scores(p, x) + a1 * noise.unsqueeze(1), -1)
        m = (A1 * noise.unsqueeze(1)).sum(-1)[:, 1:]; w = m * (1 - m)
        gbar = float((w * (1 - m)).sum() / w.sum())
        if c2 * gbar >= cs:
            As = A1 * (1 - noise).unsqueeze(1)
            ok = lastb >= 0
            on_last = As.gather(-1, lastb.clamp_min(0).unsqueeze(-1)).squeeze(-1) / As.sum(-1).clamp_min(1e-300)
            split = float(on_last[:, M.TS:][ok[:, M.TS:]].mean())
            bad.append(dict(step=k, p=round(p, 2), a1=round(a1, 2), H=round(1 + abs(a1) / max(p, 1e-9), 2),
                            split=round(split, 3), c2=round(c2, 2), c2star0=round(cs, 2), gbar=round(gbar, 3)))
    out.setdefault('sharp_fail_steps', {})[str(a)] = bad
    print(f"[5b] alpha={a}: steps with c2*gbar >= c2*_0: " + '; '.join(
        f"k={d['step']} p={d['p']} a1={d['a1']} split={d['split']} c2={d['c2']} c2*0={d['c2star0']} gbar={d['gbar']}" for d in bad), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'veto_persistence_checks2.json'), 'w'), indent=1)
