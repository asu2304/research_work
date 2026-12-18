"""Numerical checks quoted in b2_settle_lemma{1,2,3}_proof.pdf (CPU only, a few minutes).
1. toy sequence: one-group formula vs five.forward (perfect layer 1, noise vetoed); derivative vs autograd
2. real data: count model == five.py per-position loss (perfect layer 1, a2 = -1e4)
3. K_cost, K_gain with and without self-loop positions; t * dL/db2 -> Kcost - Kgain
4. accuracy of the leading order at moderate b2
5. count-model best b2 with Adam's c2 and with plain GD's c2; L(b2=-inf) vs min
Output: b2_settle_lemmas_check.json (+ stdout, saved as b2_settle_lemmas_check.log)
"""
import json, math, os, sys
import numpy as np, torch
torch.set_num_threads(4)
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src'))
import five as M
# float32: five.forward builds float32 one-hots
B = M.B_SIG
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'b2_settle_lemmas_check.json')
out = {}

# ---------------------------------------------------------------- 1. toy sequence
x = torch.tensor([[0, 1, 5, 3, 2, 0, 6, 2, 3, 1, 0, 1]])
def toy(b2, c2, i, yv):
    th = torch.tensor([0., 0., -1e4, b2, c2], requires_grad=True)
    f = M.forward(th, x, r_override=M.perfect_r(x))
    fy = f[0, i, yv]
    b = M.readout_bias(0.8)
    q = (f[0, i] + b) / (1 + b.sum())
    l = -torch.log(q[yv]); l.backward()
    return float(fy), float(th.grad[3]), float(l)
toyres = []
for (i, yv, n, k, n2, k2, Rr, Ry) in ((9, 0, 1, 0, 1, 0, 5, 2), (10, 1, 2, 1, 1, 0, 5, 1)):
    for b2, c2 in ((2.0, 1.0), (0.0, 0.0), (5.0, 2.0), (12.0, 3.0)):
        t, s = math.exp(b2), math.exp(c2)
        R = s * n2 + Rr; Rg = s * k2 + Ry; g = Rg / R
        f = (t * k + Rg) / (t * n + R)
        d = -t * R * (k - n * g) / ((t * n + R) ** 2 * (f + B))
        fm, dm, lm = toy(b2, c2, i, yv)
        toyres.append(dict(i=i, y=yv, b2=b2, c2=c2, f_formula=f, f_model=fm, d_formula=d, d_autograd=dm,
                           R=R, g=g, loss=lm))
        print(f'toy i={i} y={yv} b2={b2} c2={c2}: f {f:.10f} vs {fm:.10f} | dl/db2 {d:.10e} vs {dm:.10e}')
out['toy'] = toyres

# ---------------------------------------------------------------- 2-5. real data
grid = np.arange(0, 40.01, 0.25)
res = []
for a in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99):
    tr = M.load(a, 'train'); X, Y = tr['x'][:5000], tr['y'][:5000]
    pv = M.prev_signal(X); sig = X < M.VS
    cols = {k: [] for k in ('n', 'k', 'n2', 'k2', 'R', 'Ry', 'same', 'b', 'i')}
    for i in range(M.TS, M.T):
        q = sig[:, i] & (Y[:, i] < M.VS)
        sk = sig[:, :i]; is_y = X[:, :i] == Y[:, i].unsqueeze(1)
        v = X[:, i]; sp = pv[:, i]
        gv = sk & (pv[:, :i] == v.unsqueeze(1))
        gs = sk & (pv[:, :i] == sp.unsqueeze(1)) & ~gv
        rest = sk & ~gv & ~gs
        for name, val in (('n', gv.sum(1)), ('k', (gv & is_y).sum(1)), ('n2', gs.sum(1)),
                          ('k2', (gs & is_y).sum(1)), ('R', rest.sum(1)), ('Ry', (rest & is_y).sum(1)),
                          ('same', (sp == v).long()), ('b', torch.arange(X.shape[0])),
                          ('i', torch.full((X.shape[0],), i))):
            cols[name].append(val[q])
    c = {k_: torch.cat(v_).double().numpy() for k_, v_ in cols.items()}
    THa = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{M.afmt(a)}.npz'))['theta']
    THg = np.load(os.path.join(F22, 'runs', 'gd_lr30', f'traj_x_{M.afmt(a)}.npz'))['theta']
    c2a, c2g = float(THa[1000, 4]), float(THg[-1, 4])

    def parts(c2):
        s = math.exp(c2)
        w = np.where(c['same'] > 0, s, 1.0)                    # group v's own extra weight
        Rabs = np.where(c['same'] > 0, c['R'], s * c['n2'] + c['R'])
        Ryabs = np.where(c['same'] > 0, c['Ry'], s * c['k2'] + c['Ry'])
        return w, Rabs / w, Ryabs / w                          # R and Rg relative to group v's weight

    def loss(b2, c2):
        w, R, Rg = parts(c2); t = math.exp(b2)
        num = t * c['k'] + Rg; den = t * c['n'] + R
        f = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
        return float(np.mean(-np.log(f + B)))

    def dloss(b2, c2):                                       # exact d/db2 of the mean, lemma 1
        w, R, Rg = parts(c2); t = math.exp(b2); n, k = c['n'], c['k']
        ok = n > 0
        g = np.where(R > 0, Rg / np.maximum(R, 1e-300), 0.0)
        f = np.where(ok, (t * k + Rg) / np.maximum(t * n + R, 1e-300), 0.0)
        d = np.where(ok, -t * R * (k - n * g) / np.maximum((t * n + R) ** 2, 1e-300) / (f + B), 0.0)
        return float(np.mean(d))

    def Ks(c2, include_self=True):
        w, R, Rg = parts(c2); n, k = c['n'], c['k']
        ok = (n > 0) if include_self else (n > 0) & (c['same'] == 0)
        g = np.where(R > 0, Rg / np.maximum(R, 1e-300), 0.0)
        nn_ = np.maximum(n, 1)
        kg = np.where(ok & (k > 0), (R / nn_ ** 2) * (k - n * g) / (k / nn_ + B), 0.0)
        kc = np.where(ok & (k == 0), R * g / (nn_ * B), 0.0)
        if include_self:
            return float(np.mean(kg)), float(np.mean(kc))
        return float(np.sum(kg) / ok.sum()), float(np.sum(kc) / ok.sum())

    Kg, Kc = Ks(c2a, True); Kg0, Kc0 = Ks(c2a, False)
    conv = {b2: math.exp(b2) * dloss(b2, c2a) for b2 in (6, 8, 10, 12, 15, 20, 25, 30, 40)}
    La = np.array([loss(b, c2a) for b in grid]); Lg = np.array([loss(b, c2g) for b in grid])
    # lemma 2: unified exact form t*dl = lead / ((1+eps)(1+eps(g+b)/(k/n+b))), lead = -R(k-ng)/(n^2(k/n+b));
    # explicit bound |t*dL - (Kc-Kg)| <= C1/t, C1 = E[|lead| (R/n)(1 + (g+b)/(k/n+b))]  =>  sign certified for b2 >= B0
    w_, R_, Rg_ = parts(c2a); n_, k_ = c['n'], c['k']; ok_ = n_ > 0; nn_ = np.maximum(n_, 1)
    g_ = np.where(R_ > 0, Rg_ / np.maximum(R_, 1e-300), 0.0)
    lead = np.where(ok_, -R_ * (k_ - n_ * g_) / (nn_ ** 2 * (k_ / nn_ + B)), 0.0)
    C1 = float(np.mean(np.abs(lead) * (R_ / nn_) * (1 + (g_ + B) / (k_ / nn_ + B))))
    B0 = math.log(C1 / abs(Kc - Kg))
    def unified(b2):
        t = math.exp(b2); eps = R_ / (t * nn_)
        return float(np.mean(np.where(ok_, lead / ((1 + eps) * (1 + eps * (g_ + B) / (k_ / nn_ + B))), 0.0)))
    uni_err = max(abs(unified(b) - math.exp(b) * dloss(b, c2a)) / max(abs(math.exp(b) * dloss(b, c2a)), 1e-12)
                  for b in (4.0, 8.0, 12.0, 20.0))
    lead_mean = float(np.mean(lead))
    # c2-dependence of Kc-Kg: for non-self-loop positions lead is affine in e^{c2}: e^{c2}*D1 + D0;
    # self-loop positions scale like e^{-c2} (Dm1). Kc-Kg = e^{c2} D1 + D0 + e^{-c2} Dm1 exactly.
    A_ = (c['same'] == 0) & ok_
    D1 = float(np.mean(np.where(A_, -(k_ * c['n2'] - n_ * c['k2']) / (nn_ ** 2 * (k_ / nn_ + B)), 0.0)))
    D0 = float(np.mean(np.where(A_, -(k_ * c['R'] - n_ * c['Ry']) / (nn_ ** 2 * (k_ / nn_ + B)), 0.0)))
    Sl = (c['same'] > 0) & ok_
    Dm1 = float(np.mean(np.where(Sl, -(k_ * c['R'] - n_ * c['Ry']) / (nn_ ** 2 * (k_ / nn_ + B)), 0.0)))
    s_ = math.exp(c2a); affine_err = abs(s_ * D1 + D0 + Dm1 / s_ - (Kc - Kg))
    ka = float(np.polyfit(np.log(np.arange(200, 1001)), THa[200:1001, 3], 1)[0])
    S_ = len(THg) - 1; kg_ = float(np.polyfit(np.log(np.arange(1000, S_ + 1)), THg[1000:S_ + 1, 3], 1)[0])
    def best(L):
        j = int(np.argmin(L)); return float(grid[j]) if j < len(grid) - 1 else float('inf')
    w, R, Rg = parts(c2a)
    k0 = (c['n'] > 0) & (c['k'] == 0)
    def frac_bad(b2):
        t = math.exp(b2)
        return float(np.mean(Rg[k0] / (t * c['n'][k0]) > B / 10)) if k0.any() else 0.0
    gm = np.where(R > 0, Rg / np.maximum(R, 1e-300), 0.0)
    Lminf = float(np.mean(-np.log(gm + B)))
    r = dict(alpha=a, c2_adam=c2a, c2_gd=c2g, b2_adam_1000=float(THa[1000, 3]), b2_gd_final=float(THg[-1, 3]),
             gd_steps=len(THg) - 1, npos=int(len(c['n'])),
             Kgain=Kg, Kcost=Kc, ratio=Kc / Kg, Kgain_noself=Kg0, Kcost_noself=Kc0, ratio_noself=Kc0 / Kg0,
             frac_selfloop=float(np.mean(c['same'])), frac_n0=float(np.mean(c['n'] == 0)),
             frac_k0=float(np.mean(k0)),
             t_dL={str(k_): v_ for k_, v_ in conv.items()}, Kdiff=Kc - Kg,
             best_b2_c2adam=best(La), best_b2_c2gd=best(Lg),
             Lmin=float(La.min()), L_minus_inf=Lminf, L_at40=float(La[-1]),
             frac_cond_fail_at_adam_b2=frac_bad(float(THa[1000, 3])), frac_cond_fail_at_20=frac_bad(20.0),
             C1=C1, B0_certified=B0, unified_rel_err=uni_err, lead_mean=lead_mean,
             adam_growth_200_1000=ka, gd_growth_1000_end=kg_, D1=D1, D0=D0, Dm1=Dm1, affine_err=affine_err,
             grid=grid.tolist(), L_c2adam=La.tolist(), L_c2gd=Lg.tolist(),
             tdL_grid=[math.exp(b) * dloss(b, c2a) for b in grid])
    res.append(r)
    print(f"a={a}: Kc/Kg {Kc/Kg:.3f} (no-self {Kc0/Kg0:.3f}) selfloop {r['frac_selfloop']:.3f} | best b2 adam-c2 "
          f"{r['best_b2_c2adam']} gd-c2 {r['best_b2_c2gd']} | Adam b2 {r['b2_adam_1000']:.2f} GD b2 {r['b2_gd_final']:.2f}"
          f" | Kc-Kg {Kc-Kg:.4f} t*dL " + ' '.join(f'{b}:{v:.4f}' for b, v in conv.items()) +
          f" | L(-inf) {Lminf:.4f} Lmin {La.min():.4f} L(40) {La[-1]:.4f} | cond fail @adam {r['frac_cond_fail_at_adam_b2']:.3f} @20 {r['frac_cond_fail_at_20']:.3f}",
          flush=True)
    print(f"   C1 {C1:.1f}  B0(certified sign) {B0:.2f}  unified-form rel err {uni_err:.1e}  mean(lead) {lead_mean:.4f}"
          f"  Adam growth/e-fold {ka:.2f}  GD growth/e-fold {kg_:.2f}\n   Kc-Kg = e^c2*{D1:.4f} + {D0:.4f} + e^-c2*{Dm1:.4f} (err {affine_err:.1e})", flush=True)
    if a in (0.4, 0.8):
        nb = 200; b2v, c2v = 7.0, c2a
        th = torch.tensor([0., 0., -1e4, b2v, c2v])
        f = M.forward(th, X[:nb], r_override=M.perfect_r(X[:nb]))
        bb = M.readout_bias(a)
        nll = M.token_nll(f, Y[:nb], bb)
        sel = c['b'] < nb
        Z = 1 + float(bb.sum())
        w, R, Rg = parts(c2v); t = math.exp(b2v)
        fcount = np.where(c['n'] > 0, (t * c['k'] + Rg) / np.maximum(t * c['n'] + R, 1e-300),
                          Rg / np.maximum(R, 1e-300))
        lc = -np.log((fcount + B) / Z)[sel]
        lm = nll[c['b'][sel].astype(int), c['i'][sel].astype(int)].numpy()
        print(f'   count model vs five.forward on {sel.sum()} positions: max |diff| = {np.abs(lc - lm).max():.2e}')
        r['count_vs_model_maxdiff'] = float(np.abs(lc - lm).max()); r['count_vs_model_npos'] = int(sel.sum())
out['real'] = res
json.dump(out, open(OUT, 'w'), indent=1)
