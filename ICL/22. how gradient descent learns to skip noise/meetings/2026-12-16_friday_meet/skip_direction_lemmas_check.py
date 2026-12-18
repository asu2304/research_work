"""Scratch check for skip_direction lemma docs (CPU only).
(1) Adam step 1 and step 2 formulas vs the recorded run (runs/main/traj_x_*.npz).
(2) channel formulas on the FULL training set at theta=0 -> U0, W0, P_b, P_c;
    P_b, P_c vs recorded -g0; first-order prediction eta_b U0 + eta_c W0 vs recorded g1 (exact grad at theta1).
"""
import json, math, os, sys
import numpy as np, torch
torch.set_num_threads(4)
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src'))
import five as M
VS = M.VS
LR, B1, B2, EPS, SQ = 1.0, 0.9, 0.999, 1e-8, M.SQ


def channels(x, y, alpha):
    B, T = x.shape; TS = T // 2
    oh = torch.nn.functional.one_hot(x, M.V).double(); nz = (x >= VS).double()
    cnt = torch.cumsum(oh, 1); ncnt = torch.cumsum(nz, 1)
    j = torch.arange(T).double(); nk = j.clamp_min(1)
    h = torch.zeros_like(oh); h[:, 1:] = cnt[:, :-1] / nk[1:].view(1, -1, 1); h[:, 0] = oh[:, 0]
    nub = torch.zeros(B, T, dtype=torch.double); nub[:, 1:] = ncnt[:, :-1] / nk[1:]
    kc = torch.cumsum(oh * j.view(1, -1, 1), 1)
    s_k = torch.zeros_like(oh); s_k[:, 1:] = kc[:, :-1]
    c_k = torch.zeros_like(oh); c_k[:, 1:] = cnt[:, :-1]
    rec = -((j.view(1, -1, 1) * c_k - s_k) - ((j + 1) / 2).view(1, -1, 1) * c_k) / nk.view(1, -1, 1); rec[:, 0] = 0
    hS, rS = h[..., :VS], rec[..., :VS]
    b = M.readout_bias(alpha).double()
    out = torch.zeros(8, dtype=torch.double)
    for i in range(TS, T):
        sig = (x[:, i] < VS).double()
        fy = h[:, i].gather(1, y[:, i:i + 1]).squeeze(1)
        w = 1.0 / (fy + b[y[:, i]])
        hit = (x[:, :i] == y[:, i:i + 1]).double()
        cv = lambda phi: ((hit - fy.unsqueeze(1)) * phi).mean(1)
        v = x[:, i].clamp_max(VS - 1).view(-1, 1, 1).expand(-1, i, 1)
        hx = h[:, :i].gather(2, v).squeeze(-1); rx = rec[:, :i].gather(2, v).squeeze(-1)
        hh = (hS[:, :i] * hS[:, i:i + 1]).sum(-1)
        rq = (hS[:, :i] * rS[:, i:i + 1]).sum(-1)          # query term <rec_i, h_j>
        rk = (rS[:, :i] * hS[:, i:i + 1]).sum(-1)          # key term   <h_i, rec_j>
        out[0] += (w * sig * cv(rx)).sum()
        out[1] += (w * sig * cv(-nub[:, :i] * hx)).sum()
        out[2] += (w * cv(rq + rk)).sum()
        out[3] += (w * cv(-(nub[:, i:i + 1] + nub[:, :i]) * hh)).sum()
        out[4] += (w * sig * cv(hx)).sum()
        out[5] += (w * cv(hh)).sum()
        out[6] += (w * cv(rk)).sum()
        out[7] += (w * cv(rq)).sum()
    return (out / (B * (T - TS))).numpy()   # -U_p,-U_a1,-W_p,-W_a1,P_b,P_c,-W_p(key),-W_p(query)


def adam1(g):            # logit-unit step 1 from logit gradient g
    gr = g / SQ
    return -LR * gr / (abs(gr) + EPS) / SQ


def adam2_fresh(g):      # coordinate with grad 0 at step 1 and g at step 2
    gr = g / SQ
    return -LR * gr / ((1 + B1) * (abs(gr) / math.sqrt(1 + B2) + EPS)) / SQ


res = []
for a in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0):
    d = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))
    TH, G = d['theta'], d['grad']
    s1 = [adam1(g) if g != 0 else 0.0 for g in G[0]]
    s2 = [adam2_fresh(G[1][k]) if G[1][k] != 0 else 0.0 for k in (0, 1)]
    tr = M.load(a, 'train'); x, y = tr['x'], tr['y']
    ch = channels(x, y, a)
    eta_b, eta_c = TH[1][3], TH[1][4]
    pred_g = [-(eta_b * ch[0] + eta_c * ch[2]), -(eta_b * ch[1] + eta_c * ch[3])]   # g = eta_b U0 + eta_c W0
    r = dict(alpha=a, n=int(x.shape[0]), th1=TH[1].tolist(), th1_pred=s1, th2_pl=TH[2][:2].tolist(), th2_pl_pred=s2,
             g0=G[0].tolist(), g1=G[1].tolist(), ch=ch.tolist(), pred_g1_pa1=pred_g)
    res.append(r)
    print(f"a={a}: th1 {np.round(TH[1],6)} pred {np.round(s1,6)} | th2(p,a1) {np.round(TH[2][:2],6)} pred {np.round(s2,6)}")
    print(f"   P_b {ch[4]:.6e} vs -g0 {-G[0][3]:.6e} | P_c {ch[5]:.6e} vs -g0 {-G[0][4]:.6e}")
    print(f"   chans -U_p {ch[0]:+.5e} -U_a1 {ch[1]:+.5e} -W_p {ch[2]:+.5e} (key {ch[6]:+.4e} query {ch[7]:+.4e}) -W_a1 {ch[3]:+.5e}")
    print(f"   g1(p,a1) recorded {G[1][0]:+.5e} {G[1][1]:+.5e} | first-order {pred_g[0]:+.5e} {pred_g[1]:+.5e}", flush=True)
json.dump(res, open(os.path.expanduser('~/.cache/ashu_tmp/skipdir/check_steps.json'), 'w'), indent=1)
