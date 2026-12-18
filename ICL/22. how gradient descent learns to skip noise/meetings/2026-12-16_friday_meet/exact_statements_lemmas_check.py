"""
Numerical checks quoted in exact_statements_lemma{1,2,3,4}_proof.pdf.   CPU only, float64.

  L1  gating            hand example (T=6) + explicit U, W formulas vs autograd at random theta
  L2  Adam order         step-1 / step-2 sizes predicted from the Adam formula vs runs/main
  L3  query channel      d l_i / d r_i (query slot only) vs c2 * sum_j (dl/ds_ij) (r_j)_S
  L4  relabelling        l(gW, gx) = l(W, x); tie preservation on a G-symmetrised data set;
                         orbit structure of folder 18's trained (untied) solution

usage:  OMP_NUM_THREADS=4 nice python exact_statements_lemmas_check.py  > exact_statements_lemmas_check.log
"""
import itertools, math, os, sys
import numpy as np
import torch

F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src'))
import five as M

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
V, VS, T, TS, SQ = M.V, M.VS, M.T, M.TS, M.SQ
SIG = list(range(VS))


# ----------------------------------------------------------------------------- shared pieces
def mask_of(Tn):
    m = torch.triu(torch.full((Tn, Tn), float('-inf')), diagonal=0)
    m[0, 0] = 0.0
    return m


def layer1(p, a1, x):
    B, Tn = x.shape
    oh = torch.nn.functional.one_hot(x, V).double()
    nu = (x >= VS).double()
    i = torch.arange(Tn).view(-1, 1); j = torch.arange(Tn).view(1, -1)
    d = (i - j).double().clamp_min(0)
    s1 = -p * d.unsqueeze(0) + a1 * nu.unsqueeze(1)
    A1 = torch.softmax(s1 + mask_of(Tn), -1)
    return A1, A1 @ oh, d


def layer2(a2, b2, c2, x, rq, rk):
    """rq = r used on the QUERY side, rk = r used on the KEY side (same tensor normally)"""
    oh = torch.nn.functional.one_hot(x, V).double()
    nu = (x >= VS).double()
    s2 = (a2 * nu.unsqueeze(1) + b2 * (oh[..., :VS] @ rk[..., :VS].transpose(1, 2))
          + c2 * (rq[..., :VS] @ rk[..., :VS].transpose(1, 2)))
    A2 = torch.softmax(s2 + mask_of(x.shape[1]), -1)
    return A2, A2 @ oh


def losses(f, y, b):
    q = (f + b) / (f + b).sum(-1, keepdim=True)
    return -torch.log(q.gather(-1, y.unsqueeze(-1)).squeeze(-1))


def loss_scored(th, x, y, b, qmask):
    """mean of l_i over the positions where qmask is True"""
    p, a1, a2, b2, c2 = th
    _, r, _ = layer1(p, a1, x)
    _, f = layer2(a2, b2, c2, x, r, r)
    l = losses(f, y, b)
    return (l * qmask).sum() / qmask.sum()


def UW_explicit(th, x, y, b, qmask):
    """U, W of the gating identity, from the written-out chain rule (no autograd)"""
    p, a1, a2, b2, c2 = [float(t) for t in th]
    B, Tn = x.shape
    oh = torch.nn.functional.one_hot(x, V).double()
    nu = (x >= VS).double(); sg = 1 - nu
    A1, r, d = layer1(torch.tensor(p), torch.tensor(a1), x)
    A2, f = layer2(torch.tensor(a2), torch.tensor(b2), torch.tensor(c2), x, r, r)
    # dL/ds2_ij = -(1/N) w_i A2_ij (1[x_j=y_i] - f_i[y_i])        (covariance-law step)
    N = qmask.sum()
    fy = f.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    w = 1.0 / (fy + b[y])
    hit = (x.unsqueeze(1) == y.unsqueeze(2)).double()                 # [b, i, j] = 1[x_j = y_i]
    G = -(qmask * w).unsqueeze(-1) * A2 * (hit - fy.unsqueeze(-1)) / N
    # dr_j/dp = -sum_k A1_jk (d_jk - dbar_j) e_{x_k};  dr_j/da1 = sum_k A1_jk (nu_k - m_j) e_{x_k}
    dbar = (A1 * d.unsqueeze(0)).sum(-1, keepdim=True)
    m = (A1 * nu.unsqueeze(1)).sum(-1, keepdim=True)
    drp = -(A1 * (d.unsqueeze(0) - dbar)) @ oh
    dra = (A1 * (nu.unsqueeze(1) - m)) @ oh
    out = {}
    for name, dr in (('p', drp), ('a1', dra)):
        # U: sum_ij G_ij sigma_i dr_j[x_i]/d.
        drj_xi = oh[..., :VS] @ dr[..., :VS].transpose(1, 2)          # [b,i,j] = dr_j[x_i]
        U = (G * sg.unsqueeze(-1) * drj_xi).sum()
        # W: sum_ij G_ij ( <dr_i, r_j>_S + <r_i, dr_j>_S )
        t1 = dr[..., :VS] @ r[..., :VS].transpose(1, 2)
        t2 = r[..., :VS] @ dr[..., :VS].transpose(1, 2)
        Wv = (G * (t1 + t2)).sum()
        out[name] = (float(U), float(Wv))
    return out


def grad_L1(th, x, y, b, qmask, create_graph=False):
    t = th if create_graph else th.clone().requires_grad_(True)
    L = loss_scored(t, x, y, b, qmask)
    g, = torch.autograd.grad(L, t, create_graph=create_graph)
    return g


print('=' * 90)
print('LEMMA 1  GATING')
print('=' * 90)
# (a) hand example: x = 2 5 3 1 2 3, query i = 4 only (y_4 = 3)
xh = torch.tensor([[2, 5, 3, 1, 2]]); yh = torch.tensor([[5, 3, 1, 2, 3]])
qh = torch.zeros(1, 5); qh[0, 4] = 1
bh = M.readout_bias(0.6).double()
th0 = torch.zeros(5)
ex = UW_explicit(th0, xh, yh, bh, qh)
# autograd: U(0) = d/db2 [grad_(p,a1) L] at 0, W(0) = d/dc2 [...] at 0
J = torch.autograd.functional.jacobian(lambda t: grad_L1(t, xh, yh, bh, qh, create_graph=True)[:2], th0)
w = 1 / (0.25 + 0.01)
print(f'hand example, w = {w:.6f}')
print(f'  U_p  explicit {ex["p"][0]: .6f}  autograd {J[0,3]: .6f}  hand 5w/192   = {5*w/192: .6f}')
print(f'  U_a1 explicit {ex["a1"][0]: .6f}  autograd {J[1,3]: .6f}  hand 23w/576  = {23*w/576: .6f}')
print(f'  W_p  explicit {ex["p"][1]: .6f}  autograd {J[0,4]: .6f}  hand -w/192   = {-w/192: .6f}')
print(f'  W_a1 explicit {ex["a1"][1]: .6f}  autograd {J[1,4]: .6f}  hand 17w/4608 = {17*w/4608: .6f}')

# (b) real data, random theta
d = M.load(0.6, 'train')
x = d['x'][:64].long(); y = d['y'][:64].long()
b = M.readout_bias(0.6).double()
qm = torch.zeros(x.shape); qm[:, TS:] = 1
worst = 0.0
for k in range(6):
    th = torch.randn(5) * torch.tensor([1.0, 4.0, 3.0, 5.0, 5.0])
    th[0] = th[0].abs()
    g = grad_L1(th, x, y, b, qm)
    ex = UW_explicit(th, x, y, b, qm)
    pred = torch.tensor([th[3] * ex['p'][0] + th[4] * ex['p'][1], th[3] * ex['a1'][0] + th[4] * ex['a1'][1]])
    rel = float((pred - g[:2]).abs().max() / g[:2].abs().max())
    worst = max(worst, rel)
    print(f'  theta={np.round(th.numpy(),2)}  autograd {g[:2].numpy()}  b2U+c2W {pred.numpy()}  rel.err {rel:.1e}')
print(f'  worst relative error over 6 random theta: {worst:.1e}')
for k in range(3):
    th = torch.randn(5) * 3; th[3] = 0; th[4] = 0
    g = grad_L1(th, x, y, b, qm)
    print(f'  b2=c2=0, theta={np.round(th.numpy(),2)}:  grad_(p,a1) = {g[:2].numpy()}')

print()
print('=' * 90)
print('LEMMA 2  ADAM ORDER  (runs/main, float32 training)')
print('=' * 90)
b1, b2_, eps, lr = 0.9, 0.999, 1e-8, 1.0
k2 = (1 - b1) / (1 - b1 ** 2) / math.sqrt((1 - b2_) / (1 - b2_ ** 2))
print(f'step-2 factor for a coordinate whose step-1 gradient was 0:  sqrt(1+beta2)/(1+beta1) = {math.sqrt(1+b2_)/(1+b1):.6f}  (= {k2:.6f})')
print(f'   in logits: {k2/SQ:.6f};  step-1 size in logits: {1/SQ:.6f}')
alphas = ['0.2', '0.25', '0.3', '0.35', '0.4', '0.45', '0.5', '0.55', '0.6', '0.65', '0.7', '0.75',
          '0.8', '0.85', '0.9', '0.95', '0.975', '0.99', '1.0']
e1max = e2max = 0.0
short = []
for a in alphas:
    tr = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{a}.npz'))
    th, gr = tr['theta'].astype(np.float64), tr['grad'].astype(np.float64)
    graw0 = gr[0] / SQ                                    # dL/d(raw) = dL/d(logit) / SQ
    pred1 = -lr * graw0 / (np.abs(graw0) + eps) / SQ      # logits
    e1max = max(e1max, np.abs(pred1 - th[1]).max())
    graw1 = gr[1] / SQ
    m2 = (1 - b1) * graw1; v2 = (1 - b2_) * graw1 ** 2   # for coordinates with g_0 = 0
    pred2 = -lr * (m2 / (1 - b1 ** 2)) / (np.sqrt(v2 / (1 - b2_ ** 2)) + eps) / SQ
    e2max = max(e2max, np.abs(pred2[:2] - (th[2, :2] - th[1, :2])).max())
    ratio = np.abs(th[1]) / (1 / SQ)
    short.append((a, ratio))
print(f'max |predicted - observed| step 1 (all 5 numbers, 19 alphas): {e1max:.2e} logits')
print(f'max |predicted - observed| step 2 (p, a1, 19 alphas):         {e2max:.2e} logits')
print('step-1 |move| / (eta/SQ)  for (p, a1, a2, b2, c2):')
for a, r in short:
    print(f'   alpha={a:>5}:  ' + '  '.join(f'{v:.5f}' for v in r))
tr = np.load(os.path.join(F22, 'runs', 'main', 'traj_x_1.0.npz'))
print(f'alpha=1.0: max |a1|, |a2| over 1001 snapshots = {np.abs(tr["theta"][:,1]).max()}, {np.abs(tr["theta"][:,2]).max()}')

print()
print('=' * 90)
print('LEMMA 3  QUERY-SIDE CHANNEL')
print('=' * 90)
# query-slot derivative vs formula, at random theta, signal and noise queries
x8 = x[:8]; y8 = y[:8]
worst = {0: 0.0, 1: 0.0}
for k in range(4):
    th = torch.randn(5) * torch.tensor([1.0, 4.0, 3.0, 5.0, 5.0]); th[0] = th[0].abs()
    p, a1, a2, bb, c2 = th
    _, r, _ = layer1(p, a1, x8)
    rq = r.clone().requires_grad_(True)
    A2, f = layer2(a2, bb, c2, x8, rq, r)
    l = losses(f, y8, b)
    for (bi, i) in [(0, 60), (1, 70), (2, 80), (3, 90), (4, 55), (5, 65), (6, 75), (7, 85)]:
        gq, = torch.autograd.grad(l[bi, i], rq, retain_graph=True)
        gq = gq[bi, i]
        # formula: c2 * sum_j (dl/ds_ij) (r_j)_S, dl/ds_ij = -w A_ij (1[x_j=y]-f[y])
        fy = f[bi, i, y8[bi, i]]; ww = 1 / (fy + b[y8[bi, i]])
        hit = (x8[bi] == y8[bi, i]).double()
        dls = -ww * A2[bi, i] * (hit - fy)
        rS = r[bi].clone(); rS[:, VS:] = 0
        form = c2 * (dls.unsqueeze(-1) * rS).sum(0)
        kind = int(x8[bi, i] >= VS)
        err = float((form - gq).abs().max() / (gq.abs().max() + 1e-300))
        worst[kind] = max(worst[kind], err)
print(f'  worst rel. error, query slot, SIGNAL queries: {worst[0]:.1e};  NOISE queries: {worst[1]:.1e}')
# c2 = 0, b2 != 0 : query slot derivative exactly 0 (signal query too); noise-query grad wrt (p,a1) = 0
th = torch.tensor([0.7, -3.0, -2.0, 6.0, 0.0])
p, a1, a2, bb, c2 = th
_, r, _ = layer1(p, a1, x8)
rq = r.clone().requires_grad_(True)
A2, f = layer2(a2, bb, c2, x8, rq, r)
l = losses(f, y8, b)
mx = 0.0
for bi in range(8):
    for i in range(TS, T):
        gq, = torch.autograd.grad(l[bi, i], rq, retain_graph=True)
        mx = max(mx, float(gq.abs().max()))
print(f'  c2=0, b2=6: max |dl_i/dr_i (query slot)| over 400 queries = {mx}')
tt = th.clone().requires_grad_(True)
p, a1, a2, bb, c2 = tt
_, r, _ = layer1(p, a1, x8)
_, f = layer2(a2, bb, c2, x8, r, r)
l = losses(f, y8, b)
nm = (x8 >= VS)
nm[:, :TS] = False
Ln = l[nm].sum()
gn, = torch.autograd.grad(Ln, tt)
sm = (x8 < VS); sm[:, :TS] = False
tt2 = th.clone().requires_grad_(True)
p, a1, a2, bb, c2 = tt2
_, r, _ = layer1(p, a1, x8)
_, f = layer2(a2, bb, c2, x8, r, r)
gs, = torch.autograd.grad(losses(f, y8, b)[sm].sum(), tt2)
print(f'  c2=0, b2=6: grad_(p,a1) of the summed NOISE-query losses  = {gn[:2].numpy()}')
print(f'              grad_(p,a1) of the summed SIGNAL-query losses = {gs[:2].numpy()}')

# running example of 0_notation: positions 1..12 -> indices 0..11, query index 11 (x=4), y=3
xr = torch.tensor([[2, 3, 1, 2, 0, 6, 2, 5, 3, 1, 2, 4]])
yr = torch.tensor([[3, 1, 2, 0, 6, 2, 5, 3, 1, 2, 4, 3]])
rp = M.perfect_r(xr).double()
c2s = 1e-7
rq = rp.clone().requires_grad_(True)
A2, f = layer2(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(c2s), xr, rq, rp)
l = losses(f, yr, b)
gq, = torch.autograd.grad(l[0, 11], rq)
dirn = -gq[0, 11, :VS] / c2s
w12 = 1 / (2 / 11 + 0.01)
print(f'  running example, query 12: -dl/dr_12 / c2 (signal slots) = {dirn.numpy()}')
print(f'     predicted w*(-4,-4,14,-4)/121, w={w12:.5f}:            {(w12*torch.tensor([-4.,-4,14,-4])/121).numpy()}')

# same example, post-SIGNAL query 10 (index 9, x=1, y=2): query slot still reached through c2
rq = rp.clone().requires_grad_(True)
A2, f = layer2(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(c2s), xr, rq, rp)
l = losses(f, yr, b)
gq, = torch.autograd.grad(l[0, 9], rq)
w10 = 1 / (1 / 3 + 0.01)
print(f'  running example, query 10 (signal): -dl/dr_10 / c2 = {(-gq[0, 9, :VS] / c2s).numpy()}')
print(f'     predicted w*(1,2,-4,-1)/27, w={w10:.5f}:               {(w10*torch.tensor([1.,2,-4,-1])/27).numpy()}')

print()
print('=' * 90)
print('LEMMA 4  RELABELLING SYMMETRY')
print('=' * 90)
G = []
for ps in itertools.permutations(range(VS)):
    for pn in itertools.permutations(range(VS, V)):
        G.append(np.array(list(ps) + list(pn)))
print(f'|G| = {len(G)}')


def untied_loss(Wd, x, y, b, mean=True):
    """folder-18 block parametrisation, in logits. Wd = dict(t1 8x8, P 100x100, A 8x8, B 4x4, C 4x4)"""
    Bn, Tn = x.shape
    oh = torch.nn.functional.one_hot(x, V).double()
    s1 = (oh @ Wd['t1'] @ oh.transpose(1, 2)) + Wd['P'][:Tn, :Tn].unsqueeze(0)
    A1 = torch.softmax(s1 + mask_of(Tn), -1)
    r = A1 @ oh
    rs = r[..., :VS]
    s2 = (oh @ Wd['A'] @ oh.transpose(1, 2) + oh[..., :VS] @ Wd['B'] @ rs.transpose(1, 2)
          + rs @ Wd['C'] @ rs.transpose(1, 2))
    A2 = torch.softmax(s2 + mask_of(Tn), -1)
    f = A2 @ oh
    l = losses(f, y, b)[:, TS:]
    return l.mean() if mean else l


def act(g, Wd):
    """(g.W)[g u, g v] = W[u, v]  on token blocks; position block untouched"""
    gi = np.argsort(g)                       # g^{-1}
    gs = gi[:VS]
    out = dict(Wd)
    out['t1'] = Wd['t1'][gi][:, gi]
    out['A'] = Wd['A'][gi][:, gi]
    out['B'] = Wd['B'][gs][:, gs]
    out['C'] = Wd['C'][gs][:, gs]
    return out


def orbit_id(u, v, sq=False):
    if sq:
        return 0 if u == v else 1
    su, sv = u < VS, v < VS
    if su and sv:
        return 0 if u == v else 1            # SS diag / off
    if su and not sv:
        return 2                             # S query, N key
    if not su and sv:
        return 3                             # N query, S key
    return 4 if u == v else 5                # NN diag / off


ORB8 = np.array([[orbit_id(u, v) for v in range(V)] for u in range(V)])
ORB4 = np.array([[orbit_id(u, v, True) for v in range(VS)] for u in range(VS)])
ONAMES = ['SS-diag', 'SS-off', 'S->N', 'N->S', 'NN-diag', 'NN-off']


def spread(Wd):
    s = 0.0
    for k, O in (('t1', ORB8), ('A', ORB8), ('B', ORB4), ('C', ORB4)):
        Mx = Wd[k].detach().numpy()
        for o in np.unique(O):
            vals = Mx[O == o]
            s = max(s, float(vals.max() - vals.min()))
    return s


# (a) equivariance at a random untied W
Wr = {'t1': torch.randn(8, 8) * 3, 'P': torch.randn(T, T) * 2, 'A': torch.randn(8, 8) * 3,
      'B': torch.randn(4, 4) * 4, 'C': torch.randn(4, 4) * 4}
xs, ys = x[:32], y[:32]
mx = 0.0
rng = np.random.default_rng(1)
for k in range(10):
    g = G[rng.integers(len(G))]
    gt = torch.tensor(g)
    l0 = untied_loss(Wr, xs, ys, b, mean=False)
    l1 = untied_loss(act(g, Wr), gt[xs], gt[ys], b, mean=False)
    mx = max(mx, float((l0 - l1).abs().max()))
print(f'(a) max |l(gW,gx) - l(W,x)| over 10 random g, 32 seqs x 50 queries, random untied W: {mx:.1e}')
gtest = G[rng.integers(len(G))]
print(f'    example g = {gtest.tolist()}  (position k holds g(k))')

# (b) symmetrised data set: 4 base sequences x 576 relabellings
base_x, base_y = x[:4], y[:4]
SX = torch.cat([torch.tensor(g)[base_x] for g in G]); SY = torch.cat([torch.tensor(g)[base_y] for g in G])
RX, RY = d['x'][1000:1000 + SX.shape[0]].long(), d['y'][1000:1000 + SX.shape[0]].long()


def adam_run(X, Y, steps=30, lr=0.1, record=False):
    Wd = {k: torch.zeros_like(v).requires_grad_(True) for k, v in Wr.items()}
    opt = torch.optim.Adam(list(Wd.values()), lr=lr)
    sp, first = [], None
    for s in range(steps):
        opt.zero_grad()
        tot = 0.0
        for c in range(0, X.shape[0], 576):
            Lc = untied_loss(Wd, X[c:c + 576], Y[c:c + 576], b) * (min(576, X.shape[0] - c) / X.shape[0])
            Lc.backward()
            tot += float(Lc)
        if s == 0:
            first = {k: v.grad.clone() for k, v in Wd.items()}
        opt.step()
        sp.append(spread(Wd))
    return Wd, sp, first, tot


Ws, sps, g0, Lfin = adam_run(SX, SY)
print(f'(b) symmetrised set ({SX.shape[0]} seqs): max within-orbit spread over 30 Adam steps = {max(sps):.1e};'
      f' final loss {Lfin:.5f}')
print('    layer-1 token-block gradient at W=0: max |.| =', float(g0['t1'].abs().max()),
      '; position block:', float(g0['P'].abs().max()))
print('    layer-2 A-block gradient at W=0 (x1e3):')
for u in range(V):
    print('      ' + ' '.join(f'{1e3*float(g0["A"][u, v]):8.4f}' for v in range(V)))
print('    B-block gradient at W=0 (x1e3):')
for u in range(VS):
    print('      ' + ' '.join(f'{1e3*float(g0["B"][u, v]):8.4f}' for v in range(VS)))
print('    orbit values after 30 steps (logits):')
for k, O, nm in (('t1', ORB8, ONAMES), ('A', ORB8, ONAMES), ('B', ORB4, ['diag', 'off']), ('C', ORB4, ['diag', 'off'])):
    Mx = Ws[k].detach().numpy()
    print(f'      {k:>2}: ' + ', '.join(f'{nm[o]} {Mx[O == o].mean():+.4f}' for o in np.unique(O)))
Wu, spu, _, Lu = adam_run(RX, RY)
print(f'    same, UNsymmetrised set ({RX.shape[0]} ordinary seqs): max within-orbit spread = {max(spu):.2e}'
      f' (step 1: {spu[0]:.2e}, step 30: {spu[-1]:.2e})')

# (c) folder 18's trained untied solution
print('(c) folder 18 trained solution (logits): orbit means [spread = max-min within orbit]')
for a in (0.6, 0.8, 1.0):
    sd = torch.load(os.path.join(M.RUN18, f'model_final_seed0_x_{a}.pth'), map_location='cpu', weights_only=False)
    W1 = sd['layer1.W_qk'].double().numpy() / SQ
    W2 = sd['layer2.W_qk'].double().numpy() / SQ
    d1 = V + T
    blocks = {'L1 token': (W1[0:V, 0:V], ORB8, ONAMES), 'L2 A': (W2[0:V, 0:V], ORB8, ONAMES),
              'L2 B': (W2[0:VS, d1:d1 + VS], ORB4, ['diag', 'off']),
              'L2 C': (W2[d1:d1 + VS, d1:d1 + VS], ORB4, ['diag', 'off'])}
    print(f'  alpha={a}')
    for nmb, (Mx, O, nm) in blocks.items():
        mean = {o: Mx[O == o].mean() for o in np.unique(O)}
        sp = {o: Mx[O == o].max() - Mx[O == o].min() for o in np.unique(O)}
        print(f'    {nmb:>8}: ' + ', '.join(f'{nm[o]} {mean[o]:+.2f} [{sp[o]:.2f}]' for o in mean))
        if len(mean) == 6:
            print(f'              veto_S = S->N - SSoff = {mean[2]-mean[1]:+.2f}, veto_N = NNoff - N->S = {mean[5]-mean[3]:+.2f},'
                  f' bonus_S = {mean[0]-mean[1]:+.2f}, bonus_N = {mean[4]-mean[5]:+.2f}')
