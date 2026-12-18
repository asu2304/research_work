"""
Numerical checks quoted in veto_persistence_lemma1..5_proof.pdf  (CPU only, float64, small samples).

  [1] gain lemma          : split among signal keys does not move with a1; dm/da1 = m(1-m)
  [2] exact reduction      : dL/da1 (autograd) = sum_j m_j(1-m_j) Gamma_j, Gamma_j = -dL/dg_j (autograd)
  [3] idealised Q / K signs: layer 1 replaced by r_j = g_j e_{pv(j)}, noise vetoed (a2=-30);
                             query-side and key-side gains as separate copies; mean Gamma^Q, Gamma^K
                             at test positions of gain gamma, for c2 = c2*_0 + delta
  [4] cliff statistics at GD's final theta (Adam, step 1000)
  [5] along Adam training: at steps with c2 > c2*_0, is c2 * gbar < c2*_0 (gbar = m(1-m)-weighted gain)?
Run:  OMP_NUM_THREADS=4 nice python veto_persistence_checks.py > veto_persistence_checks.log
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
rng = np.random.default_rng(0)


def c2star0(a, b2):
    return b2 / 2 + 0.5 * math.log((1 - a) / a) + KAPPA


def layer1(p, a1, x):
    """layer-1 attention, noise mass m, signal-only split rtilde (a1-free), r"""
    Tn = x.shape[1]
    oh = torch.nn.functional.one_hot(x, M.V).double()
    noise = (x >= M.VS).double()
    mask = M.causal_mask(Tn, dev).double()
    s1 = -p * M.dist(Tn, dev).double().unsqueeze(0) + a1 * noise.unsqueeze(1)
    A1 = torch.softmax(s1 + mask, -1)
    m = (A1 * noise.unsqueeze(1)).sum(-1)
    return A1, m, oh, noise


def layer2_loss(rs_q, rs_k, x, y, oh, noise, a2, b2, c2, alpha):
    """layer 2 + readout + loss on [TS,T). rs_q / rs_k: signal slots of r used in the query / key role"""
    Tn = x.shape[1]
    mask = M.causal_mask(Tn, dev).double()
    qtok = oh[..., :M.VS]
    s2 = a2 * noise.unsqueeze(1) + b2 * (qtok @ rs_k.transpose(1, 2)) + c2 * (rs_q @ rs_k.transpose(1, 2))
    A2 = torch.softmax(s2 + mask, -1)
    f = A2 @ oh
    b = M.readout_bias(alpha, dev).double()
    q = (f + b) / (f + b).sum(-1, keepdim=True)
    nll = -torch.log(q.gather(-1, y.unsqueeze(-1)).squeeze(-1))
    return nll[:, M.TS:].mean()


out = {}
# ------------------------------------------------------------------ [1] gain lemma
tr = M.load(0.6, 'test'); x = tr['x'][:400].to(dev); y = tr['y'][:400].to(dev)
splits = []
for a1 in (0.0, -3.0, -10.0):
    A1, m, oh, noise = layer1(2.0, a1, x)
    As = A1 * (1 - noise).unsqueeze(1)
    mass = As.sum(-1, keepdim=True)
    splits.append((As / mass.clamp_min(1e-300), mass))
ok = (splits[0][1] > 1e-12) & (splits[1][1] > 1e-12) & (splits[2][1] > 1e-12)
err_split = float(max(((splits[0][0] - splits[1][0]).abs() * ok).max(), ((splits[0][0] - splits[2][0]).abs() * ok).max()))
a1t = torch.tensor(-3.0, requires_grad=True)
_, m, _, _ = layer1(2.0, a1t, x)
sel = torch.arange(1, x.shape[1])
gs = []
for t in (5, 37, 80):
    g, = torch.autograd.grad(m[:, t].sum(), a1t, retain_graph=True)
    gs.append(abs(float(g) - float((m[:, t] * (1 - m[:, t])).sum())))
err_dm = max(gs)
print(f"[1] gain lemma: max change of the signal-key split over a1 in {{0,-3,-10}}: {err_split:.1e}; "
      f"|dm/da1 - m(1-m)| (summed over 400 seqs, 3 positions): {err_dm:.1e}")
out['gain_lemma'] = dict(split_err=err_split, dm_err=err_dm)

# ------------------------------------------------------------------ [2] exact reduction (v)(a)
red = []
for name, a, th in (('GD step 1000, alpha=0.6', 0.6, None), ('random point, alpha=0.4', 0.4, [3.1, -7.3, -2.2, 6.5, 4.4]),
                    ('random point, alpha=0.8', 0.8, [1.2, -2.5, -6.0, 9.0, 2.0])):
    if th is None:
        th = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta'][1000].tolist()
    tr = M.load(a, 'test'); x = tr['x'][:400].to(dev); y = tr['y'][:400].to(dev)
    p, a1, a2, b2, c2 = th
    # (i) direct autograd of the real model
    a1t = torch.tensor(a1, requires_grad=True)
    A1, m, oh, noise = layer1(p, a1t, x)
    r = A1 @ oh
    L = layer2_loss(r[..., :M.VS], r[..., :M.VS], x, y, oh, noise, a2, b2, c2, a)
    dLda1, = torch.autograd.grad(L, a1t)
    # (ii) gain form: r_S = g * rtilde, rtilde a1-free
    with torch.no_grad():
        A1, m, oh, noise = layer1(p, a1, x)
        rS = (A1 @ oh)[..., :M.VS]
        gain = (1 - m)
        rt = rS / gain.clamp_min(1e-300).unsqueeze(-1)
    g = gain.clone().requires_grad_(True)
    rs = g.unsqueeze(-1) * rt
    L2 = layer2_loss(rs, rs, x, y, oh, noise, a2, b2, c2, a)
    dLdg, = torch.autograd.grad(L2, g)
    Gamma = -dLdg
    rhs = float((m * (1 - m) * Gamma).sum())
    red.append(dict(point=name, theta=th, dL_da1=float(dLda1), sum_m1m_Gamma=rhs, loss_diff=float(L - L2)))
    print(f"[2] {name}: dL/da1 = {float(dLda1):+.10e}   sum_j m(1-m) Gamma_j = {rhs:+.10e}   "
          f"(loss difference real vs gain form {float(L-L2):.1e})")
out['reduction'] = red

# ------------------------------------------------------------------ [3] idealised Q/K signs
ideal = {}
for a in (0.6, 0.8):
    tr = M.load(a, 'test'); x = tr['x'][:1500].to(dev); y = tr['y'][:1500].to(dev)
    b2 = float(np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta'][1000][3])
    cs = c2star0(a, b2)
    oh = torch.nn.functional.one_hot(x, M.V).double(); noise = (x >= M.VS).double()
    pr = M.perfect_r(x).double()[..., :M.VS]                       # e_{pv(j)} on signal slots
    rows = []
    for gamma in (0.25, 0.5, 0.75):
        test = torch.from_numpy(rng.random(x.shape) < 0.05)
        test[:, 0] = False
        g0 = torch.where(test, torch.full(x.shape, gamma), torch.ones(x.shape))
        for dc in (-2.0, -1.0, 0.0, 1.0, 2.0):
            c2 = cs + dc
            gq = g0.clone().requires_grad_(True); gk = g0.clone().requires_grad_(True)
            L = layer2_loss(gq.unsqueeze(-1) * pr, gk.unsqueeze(-1) * pr, x, y, oh, noise, -30.0, b2, c2, a)
            dq, dk = torch.autograd.grad(L, (gq, gk))
            GQ, GK = -dq, -dk
            inW = torch.zeros(x.shape, dtype=torch.bool); inW[:, M.TS:] = True
            sel_in, sel_out = test & inW, test & ~inW
            sel_out = sel_out & (torch.arange(x.shape[1]) >= 10).unsqueeze(0)
            r = dict(gamma=gamma, c2_minus_c2star=dc, c2=c2, c2_gamma_minus_c2star=c2 * gamma - cs,
                     GQ_in=float(GQ[sel_in].mean()), GK_in=float(GK[sel_in].mean()), GK_out=float(GK[sel_out].mean()),
                     G_in=float((GQ + GK)[sel_in].mean()))
            rows.append(r)
            print(f"[3] alpha={a} b2={b2:.2f} c2*0={cs:.2f} gamma={gamma} c2-c2*={dc:+.0f} (c2*gamma-c2* = {c2*gamma-cs:+.2f}) | "
                  f"E[Gamma^Q] in-window {r['GQ_in']:+.3e} | E[Gamma^K] in {r['GK_in']:+.3e}, out {r['GK_out']:+.3e} | "
                  f"E[Gamma] in-window {r['G_in']:+.3e}", flush=True)
    ideal[str(a)] = dict(b2=b2, c2star0=cs, rows=rows)
out['idealised'] = ideal

# ------------------------------------------------------------------ [4] cliff statistics at GD's final theta
cliff = []
for a in (0.2, 0.4, 0.6, 0.8, 0.9):
    th = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta'][1000]
    p, a1, a2, b2, c2 = [float(v) for v in th]
    tr = M.load(a, 'test'); x = tr['x'][:1000].to(dev)
    with torch.no_grad():
        A1, m, oh, noise = layer1(p, a1, x)
    m = m[:, 1:]; w = m * (1 - m); g = 1 - m
    frac = float(((m > 0.01) & (m < 0.99)).double().mean())
    gbar = float((w * g).sum() / w.sum())
    cs = c2star0(a, b2)
    cliff.append(dict(alpha=a, H=1 + abs(a1) / p, frac_cliff=frac, gbar=gbar, c2=c2, c2star0=cs, c2_gbar=c2 * gbar))
    print(f"[4] alpha={a}: H={1+abs(a1)/p:.2f}  positions with 0.01<m<0.99: {100*frac:.2f}%  "
          f"m(1-m)-weighted mean gain gbar={gbar:.3f}  c2={c2:.2f} c2*0={cs:.2f}  c2*gbar={c2*gbar:.2f}")
out['cliff_final'] = cliff

# ------------------------------------------------------------------ [5] along Adam training
traj = []
for a in (0.2, 0.4, 0.6, 0.8, 0.9, 0.99):
    TH = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta']
    tr = M.load(a, 'test'); x = tr['x'][:200].to(dev)
    n_above = n_sharp = 0; worst = -1e9; max_exc = -1e9
    for k in range(2, 1001, 3):
        p, a1, a2, b2, c2 = [float(v) for v in TH[k]]
        cs = c2star0(a, b2)
        if c2 <= cs:
            continue
        with torch.no_grad():
            A1, m, oh, noise = layer1(p, a1, x)
        m = m[:, 1:]; w = m * (1 - m)
        if float(w.sum()) < 1e-12:
            continue
        gbar = float((w * (1 - m)).sum() / w.sum())
        n_above += 1; n_sharp += int(c2 * gbar < cs)
        worst = max(worst, c2 * gbar - cs); max_exc = max(max_exc, c2 - cs)
    traj.append(dict(alpha=a, steps_checked_above_balance=n_above, sharp_condition_holds=n_sharp,
                     max_excess=max_exc, max_c2gbar_minus_c2star=worst))
    print(f"[5] alpha={a}: steps (every 3rd) with c2 > c2*0: {n_above};  of these c2*gbar < c2*0 at {n_sharp};  "
          f"max excess c2-c2*0 = {max_exc:.2f};  max (c2*gbar - c2*0) = {worst:.2f}", flush=True)
out['trajectory'] = traj
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'veto_persistence_checks.json'), 'w'), indent=1)
