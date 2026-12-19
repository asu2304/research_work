"""Checks quoted in skip_seed_lemma1..3_proof (CPU, small).
(1) worked example of lemma 1: per-query mixed derivatives at theta=0 vs hand values.
(2) exact layer-1 gradient at Adam's theta_1=(0,0,a2,b2,c2) (p=a1=0): formula vs autograd.
(3) exact identity  veto = -(1-alpha)*pull - R  per data set (lemma 2), and T*R_T from e25 means.
"""
import os, sys, json, math
import torch
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src')); import five as M
# float32: five.py builds float tensors

# ---------- (1) example: table 0->{1,2},1->{0,3},2->{2,3},3->{0,1}; x=(3,5,0,1,6,0,1), query i=5
x = torch.tensor([[3, 5, 0, 1, 6, 0]]); y = torch.tensor([[5, 0, 1, 6, 0, 1]])
b = M.readout_bias(0.6)
def loss5(th):
    f = M.forward(th, x)
    q = (f[0, 5] + b) / (f[0, 5] + b).sum()
    return -torch.log(q[y[0, 5]])
th = torch.zeros(5, requires_grad=True)
g, = torch.autograd.grad(loss5(th), th, create_graph=True)
H = torch.stack([torch.autograd.grad(g[k], th, retain_graph=True)[0] for k in range(5)])
print('(1) -d2l/db2dp  =', -H[0, 3].item(), ' hand 29/126 =', 29 / 126)
print('    -d2l/db2da1 =', -H[1, 3].item(), ' hand -55/756 =', -55 / 756)
print('    -dl/db2     =', -g[3].item(), ' hand 13/63 =', 13 / 63)
# layer-1 derivative of r_2 (prefix 3,5): signal coord 3 and noise coord 5
def r2(a1):
    t = torch.zeros(5); t = t + torch.tensor([0., 1., 0., 0., 0.]) * a1
    _, P = M.forward(t, x, parts=True); return P['r'][0, 2]
J = torch.autograd.functional.jacobian(r2, torch.tensor(0.))
print('    d r_2/d a1 =', [round(v, 6) for v in J.tolist()], ' hand: -1/4 at 3, +1/4 at 5')

# ---------- (2) exact gradient at theta_1, alpha = 0.6, 2000 training sequences
a = 0.6
tr = M.load(a, 'train'); X, Y = tr['x'][:2000], tr['y'][:2000]
th1 = torch.tensor([0., 0., -0.09622496, 0.09622177, 0.09619424], requires_grad=True)
gA, = torch.autograd.grad(M.ce(th1, X, Y, a), th1)
B_, T = X.shape; V, VS = M.V, M.VS
oh = torch.nn.functional.one_hot(X, V).double(); nz = (X >= VS).double()
j = torch.arange(T).double(); nk = j.clamp_min(1)
cnt = torch.cumsum(oh, 1); ncnt = torch.cumsum(nz, 1)
h = torch.zeros_like(oh); h[:, 1:] = cnt[:, :-1] / nk[1:].view(1, -1, 1); h[:, 0] = oh[:, 0]
nub = torch.zeros(B_, T, dtype=torch.float64); nub[:, 1:] = ncnt[:, :-1] / nk[1:]
kc = torch.cumsum(oh * j.view(1, -1, 1), 1); s_k = torch.zeros_like(oh); s_k[:, 1:] = kc[:, :-1]
c_k = torch.zeros_like(oh); c_k[:, 1:] = cnt[:, :-1]
rec = (s_k - ((j - 1) / 2).view(1, -1, 1) * c_k) / nk.view(1, -1, 1); rec[:, 0] = 0
with torch.no_grad():
    f, P = M.forward(th1.detach(), X, parts=True); A2 = P["A2"].double(); f = f.double()
b2, c2 = th1[3].item(), th1[4].item(); bb = M.readout_bias(a).double()
gp = ga = 0.0
hS, rS = h[..., :VS], rec[..., :VS]
for i in range(M.TS, T):
    sig = (X[:, i] < VS).double(); yi = Y[:, i]
    fy = f[:, i].gather(1, yi.view(-1, 1)).squeeze(1); w = 1 / (fy + bb[yi])
    A = A2[:, i, :i]; hit = (X[:, :i] == yi.view(-1, 1)).double()
    cov = lambda phi: (A * (hit - fy.view(-1, 1)) * phi).sum(1)
    v = X[:, i].clamp_max(VS - 1).view(-1, 1, 1).expand(-1, i, 1)
    hx = h[:, :i].gather(2, v).squeeze(-1); rx = rec[:, :i].gather(2, v).squeeze(-1)
    hh = (hS[:, :i] * hS[:, i:i + 1]).sum(-1)
    rh = (hS[:, :i] * rS[:, i:i + 1]).sum(-1) + (rS[:, :i] * hS[:, i:i + 1]).sum(-1)
    gp += (w * (b2 * sig * cov(rx) + c2 * cov(rh))).sum().item()
    ga += (w * (b2 * sig * cov(-nub[:, :i] * hx) + c2 * cov(-(nub[:, i:i + 1] + nub[:, :i]) * hh))).sum().item()
N = B_ * (T - M.TS)
print(f'(2) theta_1, alpha=0.6: -dL/dp  formula {gp / N:+.10e}  autograd {-gA[0].item():+.10e}')
print(f'                         -dL/da1 formula {ga / N:+.10e}  autograd {-gA[1].item():+.10e}')

# ---------- (3) T*R_T from e25 (R = -veto - (1-alpha) pull, sign so that veto/pull = -(1-a) - R/pull)
e25 = json.load(open(os.path.join(F22, 'runs', 'e25_skip_seed_channels.json')))
print('(3) alpha T  veto/pull   T*R_T  (+-conservative s.e.)')
for r in e25['B_scaling']:
    al, T_, m, se = r['alpha'], r['T'], r['mean'], r['se']
    R = -m[1] - (1 - al) * m[4]
    s = math.hypot(se[1], (1 - al) * se[4])
    print(f'    {al} {T_:4d}  {m[1] / m[4]:+.3f}   {-T_ * R:+.2e} ({T_ * s:.1e})')
