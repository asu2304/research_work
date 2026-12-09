"""
E25 -- The skip seed, all four channels, and how each scales with the context length T.

Layer 1's gradient is exactly  grad_{(p,a1)} L = b2 U(theta) + c2 W(theta)  (gating).  At theta = 0
both layers attend uniformly, r_j = h_j (prefix histogram, r_0 = e_{x_0}), f_i = h_i, w_i = 1/(f_i[y_i]+b),
and the covariance law gives, with Cov_j the uniform covariance over keys j < i,

  b2 channel   -U0 = (1/N) sum_i w_i sigma_i Cov_j(hit_ij, d r_j[x_i])
  c2 channel   -W0 = (1/N) sum_i w_i         Cov_j(hit_ij, d <r_i, r_j>_S)

with the layer-1 derivatives at 0 (signal coordinates v):
  d/da1 r_j[v] = -nubar_j h_j[v]          d/dp r_j[v] = rec_j(v) = (1/j) sum_{k<j} ((j+1)/2 - (j-k)) 1[x_k=v]
so the four features are
  U_a1: -nubar_j h_j[x_i]                  U_p: rec_j(x_i)
  W_a1: -(nubar_i + nubar_j) <h_i,h_j>_S   W_p: <rec_i,h_j>_S + <h_i,rec_j>_S

Part A checks these formulas against autograd (E16) at T = 100 on the training data.
Part B samples fresh sequences (folder 14's generator, imported read-only) at T = 100..800 with the
scored window [T/2, T) and reports every channel with its standard error, to test the predicted
long-context orders:  U_p -> constant,  U_a1 ~ log T / T,  W_a1 = O(1/T),  W_p -> O(b_sig) + o(1).
Part C computes the long-context constants per transition table (all 6^4 tables, uniform start):
  S(alpha) = sum_{v,y} pi_v^2 P(v,y) (Z-I)(v,y) / (alpha pi_y + b_sig)      (b2 channel)
  R(alpha) = sum_{s,y} pi_y pi_s^2   (Z-I)(s,y) / (alpha pi_y + b_sig)      (c2 channel)
usage: python e25_skip_seed_channels.py cuda:2
"""
import importlib.util, itertools, json, math, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import five as M

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:2')
spec = importlib.util.spec_from_file_location(
    'gen14', os.path.join(M.ICL, '14. elimination final convergence confusion', 'data_generation.py'))
gen14 = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen14)
VS = M.VS


def channels(x, y, alpha, TS=None):
    """per-sequence values of the four channels (B, 4): [-U_p, -U_a1, -W_p, -W_a1], plus the
    b2 pull -dL/db2 and the c2 pull -dL/dc2 at 0 (B, 2). Window [TS, T)."""
    B, T = x.shape
    TS = T // 2 if TS is None else TS
    oh = torch.nn.functional.one_hot(x, M.V).double()
    nz = (x >= VS).double()
    cnt = torch.cumsum(oh, 1); ncnt = torch.cumsum(nz, 1)
    j = torch.arange(T, device=x.device).double(); nk = j.clamp_min(1)
    h = torch.zeros_like(oh); h[:, 1:] = cnt[:, :-1] / nk[1:].view(1, -1, 1); h[:, 0] = oh[:, 0]
    nub = torch.zeros(B, T, device=x.device, dtype=torch.double); nub[:, 1:] = ncnt[:, :-1] / nk[1:]
    kc = torch.cumsum(oh * j.view(1, -1, 1), 1)
    s_k = torch.zeros_like(oh); s_k[:, 1:] = kc[:, :-1]
    c_k = torch.zeros_like(oh); c_k[:, 1:] = cnt[:, :-1]
    dbar = (j + 1) / 2
    rec = -((j.view(1, -1, 1) * c_k - s_k) - dbar.view(1, -1, 1) * c_k) / nk.view(1, -1, 1)
    rec[:, 0] = 0
    hS, rS = h[..., :VS], rec[..., :VS]
    b = M.readout_bias(alpha, x.device).double()
    out = torch.zeros(B, 6, device=x.device, dtype=torch.double)
    for i in range(TS, T):
        sig = (x[:, i] < VS).double()
        fy = h[:, i].gather(1, y[:, i:i + 1]).squeeze(1)
        w = 1.0 / (fy + b[y[:, i]])
        hit = (x[:, :i] == y[:, i:i + 1]).double()
        cv = lambda phi: ((hit - fy.unsqueeze(1)) * phi).mean(1)
        v = x[:, i].clamp_max(VS - 1).view(-1, 1, 1).expand(-1, i, 1)
        hx = h[:, :i].gather(2, v).squeeze(-1); rx = rec[:, :i].gather(2, v).squeeze(-1)
        hh = (hS[:, :i] * hS[:, i:i + 1]).sum(-1)                         # <h_i, h_j>_S
        rh = (hS[:, :i] * rS[:, i:i + 1]).sum(-1) + (rS[:, :i] * hS[:, i:i + 1]).sum(-1)
        out[:, 0] += w * sig * cv(rx)
        out[:, 1] += w * sig * cv(-nub[:, :i] * hx)
        out[:, 2] += w * cv(rh)
        out[:, 3] += w * cv(-(nub[:, i:i + 1] + nub[:, :i]) * hh)
        out[:, 4] += w * sig * cv(hx)
        out[:, 5] += w * cv(hh)
    return out / (T - TS)


def stats(vals):
    m = vals.mean(0); se = vals.std(0) / math.sqrt(vals.shape[0])
    return m.cpu().numpy(), se.cpu().numpy()


res = {'A_check_T100': [], 'B_scaling': [], 'C_constants': {}}
NAMES = ['-U_p', '-U_a1', '-W_p', '-W_a1', 'b2_pull', 'c2_pull']

# ---------------- A: formulas vs autograd at T = 100 (same 8000 training sequences as E16)
e16 = {r['alpha']: r for r in json.load(open(os.path.join(M.F22, 'runs', 'e16_first_layer1_direction.json')))}
print('A. formula vs autograd (E16), T=100, training data')
for a in (0.2, 0.4, 0.6, 0.8, 0.99):
    tr = M.load(a, 'train'); x, y = tr['x'][:8000].to(dev), tr['y'][:8000].to(dev)
    m, _ = stats(channels(x, y, a, M.TS))
    ag = e16[a]
    row = dict(alpha=a, formula=m[:4].tolist(), autograd=[ag['negU0'][0], ag['negU0'][1], ag['negW0'][0], ag['negW0'][1]])
    res['A_check_T100'].append(row)
    print(f"  alpha={a}: " + '  '.join(f"{n} {f:+.4e}/{g:+.4e}" for n, f, g in zip(NAMES, row['formula'], row['autograd'])), flush=True)

# ---------------- B: scaling with T on fresh samples
print('B. scaling with T (fresh samples, window [T/2, T))')
for a in (0.2, 0.4, 0.6, 0.8):
    for T, n in ((100, 20000), (200, 20000), (400, 12000), (800, 6000)):
        vals = []
        rng = np.random.default_rng(250_000 + int(a * 100) * 10_000 + T)
        for _ in range(n // 2000):
            x, y, _, _ = gen14.generate_dataset(2000, T, a, 4, 8, rng)
            vals.append(channels(x.to(dev), y.to(dev), a))
        m, se = stats(torch.cat(vals))
        row = dict(alpha=a, T=T, n=n, mean=m.tolist(), se=se.tolist())
        res['B_scaling'].append(row)
        print(f"  alpha={a} T={T:4d}: " + '  '.join(f"{nm} {mm:+.3e}({ss:.0e})" for nm, mm, ss in zip(NAMES, m, se)), flush=True)
        json.dump(res, open(os.path.join(M.F22, 'runs', 'e25_skip_seed_channels.json'), 'w'), indent=1)

# ---------------- C: long-context constants per table
pairs = list(itertools.combinations(range(4), 2))


def classes_and_absorption(succ):
    """recurrent classes of the signal chain, and the long-run mass of each from a uniform first state"""
    P = np.zeros((4, 4))
    for s in range(4):
        for v in succ[s]:
            P[s, v] += 0.5
    reach = (sum(np.linalg.matrix_power(P, k) for k in range(1, 5)) > 0)   # 4 states: paths <= 4 suffice
    cls = []
    for s in range(4):
        R = set(np.nonzero(reach[s])[0])
        if s in R and all(reach[u, s] for u in R):
            c = tuple(sorted(R))
            if c not in cls:
                cls.append(c)
    Pn = sum(np.linalg.matrix_power(P, n) for n in range(4000, 4012)) / 12   # Cesaro (periods 1..4)
    start = np.full(4, 0.25) @ Pn
    return P, cls, [float(start[list(c)].sum()) for c in cls]


for a in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
    ES = ER = 0.0; negS = negR = 0
    for tab in itertools.product(pairs, repeat=4):
        P, cls, wts = classes_and_absorption(tab)
        for c, wt in zip(cls, wts):
            k = len(c); Pc = P[np.ix_(c, c)]
            A_ = np.vstack([Pc.T - np.eye(k), np.ones((1, k))])
            pi = np.linalg.lstsq(A_, np.r_[np.zeros(k), 1.0], rcond=None)[0]
            D = np.linalg.inv(np.eye(k) - Pc + np.outer(np.ones(k), pi)) - np.eye(k)
            den = a * pi + M.B_SIG
            S = float(((pi ** 2)[:, None] * Pc * D / den[None, :]).sum())
            R = float(((pi ** 2)[:, None] * D * (pi / den)[None, :]).sum())
            ES += wt * S / len(pairs) ** 4; ER += wt * R / len(pairs) ** 4
            negS += S < -1e-12; negR += R < -1e-12
    res['C_constants'][str(a)] = dict(ES=ES, ER=ER, n_negative_S=int(negS), n_negative_R=int(negR))
    print(f"C. alpha={a}: E[S]={ES:.5f}  E[R]={ER:+.3e}  (#S<0: {negS}, #R<0: {negR})", flush=True)

json.dump(res, open(os.path.join(M.F22, 'runs', 'e25_skip_seed_channels.json'), 'w'), indent=1)
