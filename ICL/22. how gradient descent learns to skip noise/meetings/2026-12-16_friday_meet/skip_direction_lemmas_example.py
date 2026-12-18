"""worked example for skip_direction_lemma4: x=(0,6,1,3,2,0), y_5=1, alpha=0.6, query i=5, theta=0."""
import os, sys
from fractions import Fraction as Fr
import torch
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src')); import five as M
xs = [0, 6, 1, 3, 2, 0]; ytgt = 1; i = 5; S = range(4)
def h(j):
    if j == 0: return {t: Fr(int(t == xs[0])) for t in range(8)}
    return {t: Fr(sum(1 for k in range(j) if xs[k] == t), j) for t in range(8)}
def nub(j): return Fr(0) if j == 0 else Fr(sum(1 for k in range(j) if xs[k] >= 4), j)
def rec(j):
    if j == 0: return {t: Fr(0) for t in range(8)}
    return {t: Fr(1, j) * sum((Fr(j + 1, 2) - (j - k)) * (xs[k] == t) for k in range(j)) for t in range(8)}
hit = [Fr(int(xs[j] == ytgt)) for j in range(i)]
f = sum(hit) / i
w = 1 / (f + Fr(1, 100))
def cov(phi): return sum(hit[j] * phi[j] for j in range(i)) / i - f * sum(phi) / i
v = xs[i]
hi, ri = h(i), rec(i)
phiUp = [rec(j)[v] for j in range(i)]
phiUa = [-nub(j) * h(j)[v] for j in range(i)]
ip = lambda a, b: sum(a[s] * b[s] for s in S)
phiWp = [ip(ri, h(j)) + ip(hi, rec(j)) for j in range(i)]
phiWa = [-(nub(i) + nub(j)) * ip(hi, h(j)) for j in range(i)]
for nm, ph in (('Up', phiUp), ('Ua1', phiUa), ('Wp', phiWp), ('Wa1', phiWa)):
    print(nm, [str(p) for p in ph], 'cov', cov(ph), 'w*cov', w * cov(ph), float(w * cov(ph)))
print('w', w, 'f', f)
for j in range(i): print(j, xs[j], 'h', {t: str(hv) for t, hv in h(j).items() if hv}, 'nub', nub(j), 'rec', {t: str(r) for t, r in rec(j).items() if r})
print('h5', {t: str(hv) for t, hv in hi.items() if hv}, 'nub5', nub(i), 'rec5', {t: str(r) for t, r in ri.items() if r})
x = torch.tensor([xs]); b = M.readout_bias(0.6)
def loss5(th):
    fq = M.forward(th, x)[0, 5]
    q = (fq + b) / (fq + b).sum(); return -torch.log(q[ytgt])
th = torch.zeros(5, requires_grad=True)
g, = torch.autograd.grad(loss5(th), th, create_graph=True)
H = torch.stack([torch.autograd.grad(g[k], th, retain_graph=True)[0] for k in range(5)])
print('autograd -d2l/db2dp', -H[0, 3].item(), '-d2l/db2da1', -H[1, 3].item(), '-d2l/dc2dp', -H[0, 4].item(), '-d2l/dc2da1', -H[1, 4].item())
print('grad at 0 (p,a1):', g[:2].tolist())
