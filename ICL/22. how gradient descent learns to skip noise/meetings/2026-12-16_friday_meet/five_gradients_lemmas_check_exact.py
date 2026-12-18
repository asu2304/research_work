# Checks for lemmas 1,2,3,8 of five_gradients (exact, finite T): tiny float64 re-implementation of src/five.py
import sys, math, itertools
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise/src')
import five
V, VS = 8, 4
def bias(alpha):
    b = torch.full((V,), 0.01); b[VS:] = 1e-9 if alpha >= 1 else (1-alpha)*(1+4*0.01)/(4*alpha); return b
def model(th, x):
    p, a1, a2, b2, c2 = th
    T = len(x); oh = torch.nn.functional.one_hot(x, V).double(); nu = (x >= VS).double()
    t = torch.arange(T).view(-1,1); k = torch.arange(T).view(1,-1)
    mask = torch.where(k < t, 0.0, -math.inf); mask[0,0] = 0.0
    s1 = -p*(t-k).clamp_min(0) + a1*nu.view(1,-1)
    A1 = torch.softmax(s1+mask, -1); r = A1 @ oh; rs = r[:, :VS]
    s2 = a2*nu.view(1,-1) + b2*(oh[:, :VS] @ rs.T) + c2*(rs @ rs.T)
    A2 = torch.softmax(s2+mask, -1); f = A2 @ oh
    return dict(A1=A1, r=r, A2=A2, f=f, s1=s1, s2=s2, nu=nu, oh=oh)
def query_loss(th, x, i, alpha):
    m = model(th, x); b = bias(alpha); y = x[i+1]
    return -torch.log((m['f'][i, y] + b[y]) / (1 + b.sum()))
x = torch.tensor([0, 1, 4, 0, 2, 1, 0])        # T=6 example, table 0->{1,2},1->{0,3},2->{1,3},3->{0,2}
alpha = 0.6
th0 = torch.tensor([0.7, -1.5, -0.8, 1.2, 0.9])
# --- Lemma 1: per-query covariance law, every query i>=1 (y = x_{i+1})
print('LEMMA 1(a): covariance law vs autograd')
for i in range(1, len(x)-1):
    th = th0.clone().requires_grad_(True)
    g = torch.autograd.grad(query_loss(th, x, i, alpha), th)[0]
    # formula: -w Cov_A(1[x_j=y], ds_ij/dtheta)
    th2 = th0.clone().requires_grad_(True)
    m = model(th2, x); A = m['A2'][i].detach(); y = x[i+1]
    phi = (x == y).double(); w = 1/(m['f'][i, y].detach() + bias(alpha)[y])
    form = torch.zeros(5)
    for a in range(5):
        ds = torch.autograd.grad(m['s2'][i].sum() if False else m['s2'][i], th2, grad_outputs=None, allow_unused=True, retain_graph=True, is_grads_batched=False) if False else None
    J = torch.autograd.functional.jacobian(lambda tt: model(tt, x)['s2'][i], th0)   # (T,5)
    J = J * (A > 0).double().view(-1,1)
    for a in range(5):
        cov = (A*phi*J[:,a]).sum() - (A*phi).sum()*(A*J[:,a]).sum()
        form[a] = -w*cov
    print(f'  i={i} y={int(y)} autograd={g.numpy()} formula={form.numpy()} maxdiff={float((g-form).abs().max()):.1e}')
# --- Lemma 2: layer-1 derivative law
print('LEMMA 1(b): layer-1 law')
J = torch.autograd.functional.jacobian(lambda tt: model(tt, x)['r'], th0)  # (T,V,5)
m = model(th0, x); A1 = m['A1']; T = len(x)
dmat = (torch.arange(T).view(-1,1) - torch.arange(T).view(1,-1)).clamp_min(0).double()
worst_p = worst_a = 0
for t in range(T):
    Ed = (A1[t]*dmat[t]).sum()
    covd = (A1[t].view(-1,1)*(dmat[t]-Ed).view(-1,1)*m['oh']).sum(0)
    mnu = (A1[t]*m['nu']).sum()
    worst_p = max(worst_p, float((J[t,:,0] + covd).abs().max()))
    worst_a = max(worst_a, float((J[t,:VS,1] + mnu*m['r'][t,:VS]).abs().max()))
    assert abs(float(mnu - (1 - m['r'][t,:VS].sum()))) < 1e-14
print(f'  max |d_p r + Cov(d,e_x)| = {worst_p:.1e};  max |d_a1 r[S] + m_nu r[S]| = {worst_a:.1e};  m_nu = 1 - 1^T r[S] checked')
t = 5
print('  worked example t=5: A1 row', A1[t,:t].numpy().round(4), ' r[S]', m['r'][t,:VS].numpy().round(4),
      ' m_nu', round(float((A1[t]*m['nu']).sum()),4), ' d_p r[S]', J[t,:VS,0].numpy().round(4), ' d_a1 r[S]', J[t,:VS,1].numpy().round(4))
# --- Lemma 3: gating and alpha=1 zeros, random sequences
print('LEMMA 1(c): exact zeros')
g = torch.Generator().manual_seed(0); worst_g = worst_1 = 0
for rep in range(50):
    xx = torch.randint(0, 8, (12,), generator=g)
    thg = torch.tensor([float(torch.rand(1,generator=g))*3, -float(torch.rand(1,generator=g))*5, -1.0, 0.0, 0.0]).requires_grad_(True)
    L = sum(query_loss(thg, xx, i, 0.6) for i in range(6, 11))
    gg = torch.autograd.grad(L, thg)[0]; worst_g = max(worst_g, float(gg[:2].abs().max()))
    xs = torch.randint(0, 4, (12,), generator=g)
    th1 = torch.tensor([1.0, -3.0, -2.0, 2.0, 1.5]).requires_grad_(True)
    L = sum(query_loss(th1, xs, i, 1.0) for i in range(6, 11))
    gg = torch.autograd.grad(L, th1)[0]; worst_1 = max(worst_1, float(gg[1:3].abs().max()))
print(f'  gating max|dL/dp|,|dL/da1| = {worst_g:.1e};  alpha=1 max|dL/da1|,|dL/da2| = {worst_1:.1e}')
# --- Lemma 8: second-order covariance law at theta0=(p,0,0,0,0) for one query
print('LEMMA 1(d): second-order law')
tb = torch.tensor([0.3, 0.0, 0.0, 0.0, 0.0])
for i in (3, 5):
    H = torch.autograd.functional.hessian(lambda tt: query_loss(tt, x, i, alpha), tb)
    m = model(tb, x); A = m['A2'][i]; y = x[i+1]; phi = (x == y).double(); w = 1/(m['f'][i,y] + bias(alpha)[y])
    Js = torch.autograd.functional.jacobian(lambda tt: model(tt, x)['s2'][i], tb)                       # (T,5)
    Hs = torch.autograd.functional.jacobian(lambda tt: torch.autograd.functional.jacobian(lambda u: model(u, x)['s2'][i], tt, create_graph=True), tb)  # (T,5,5)
    keep = (A > 0).double()
    Js = Js*keep.view(-1,1); Hs = Hs*keep.view(-1,1,1)
    E = lambda v: (A*v).sum()
    def cov(u, v): return E(u*v) - E(u)*E(v)
    def k3(u, v, z): return E((u-E(u))*(v-E(v))*(z-E(z)))
    Hf = torch.zeros(5,5)
    for a in range(5):
        for bb in range(5):
            Hf[a,bb] = -w*(cov(phi, Hs[:,a,bb]) + k3(phi, Js[:,a], Js[:,bb])) + w**2*cov(phi, Js[:,a])*cov(phi, Js[:,bb])
    print(f'  i={i}: max|H_autograd - H_formula| = {float((H-Hf).abs().max()):.1e};  H[p,p],H[p,a1],H[p,a2],H[a1,a1],H[a1,a2] =',
          [round(float(H[a,b]),17) for a,b in ((0,0),(0,1),(0,2),(1,1),(1,2))])
# cross-check the tiny model against src/five.py (float32 there)
torch.set_default_dtype(torch.float32); xb = x.view(1,-1); f5 = five.forward(th0.float(), xb)[0].double(); torch.set_default_dtype(torch.float64); m = model(th0, x)
print('model vs five.forward max diff (five.py is float32):', float((f5 - m['f']).abs().max()))
