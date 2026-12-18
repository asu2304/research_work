import sys, math, time, numpy as np
sys.path.insert(0, '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise/experiments')
import e36_limA_core as A
KW = dict(h=0.02, hr=0.02, budget=1500, key_budget=1500, tol=1e-6)   # = BASE settings of e36_limA_points.py
KWF = dict(h=0.01, hr=0.01, budget=3000, key_budget=4000, tol=1e-7)  # = FINE settings
mats, W = A.class_decomposition(); cw = W.mean(0)
print('n classes', len(mats), 'sizes', sorted(set(len(m) for m in mats)))
# pick the 3-state class 0->{1,2},1->{0,2},2->{0,1}
P3 = np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
alpha = 0.6
# ---- Lemma 4: analytic G vs central finite differences of L_inf (same atoms)
th = np.array([2.0, -4.0, -1.5, 3.0, 1.5])
t0 = time.time()
res = A.class_eval(P3, alpha, th, **KWF)
fd = np.zeros(5)
for a in range(5):
    h = 1e-5; tp = th.copy(); tm = th.copy(); tp[a] += h; tm[a] -= h
    fd[a] = (A.class_eval(P3, alpha, tp, **KWF)['L'] - A.class_eval(P3, alpha, tm, **KWF)['L']) / (2*h)
print('L4 analytic', res['G'], '\n   FD      ', fd, '\n   maxdiff', np.abs(res['G']-fd).max(), f'{time.time()-t0:.0f}s')
# ---- Lemma 6: perfect-layer-1 closed form vs engine at p large, a1 very negative
def perfect_class(theta, alpha, P):
    p, a1, a2, b2, c2 = theta; k = len(P); pi = A.stationary(P); bs, bn = A.bias(alpha)
    zeta = alpha / (alpha + (1 - alpha) * math.exp(a2))
    Ga2s = Gb2 = Gc2n = Gc2s = 0.0
    for s in range(k):
        om = pi.copy(); om[s] *= math.exp(c2); Wt = om/om.sum(); m = Wt @ P
        for y in range(k):
            if P[s, y] == 0: continue
            q = pi[s]*P[s, y]; den = zeta*m[y]+bs
            Ga2s += (1-alpha)*q*m[y]/den; Gc2n += q*zeta*Wt[s]*(P[s, y]-m[y])/den
        for v in range(k):
            if P[s, v] == 0: continue
            om = pi.copy(); om[v] *= math.exp(b2); om[s] *= math.exp(c2); Wt = om/om.sum(); m = Wt @ P
            for y in range(k):
                if P[v, y] == 0: continue
                q = pi[s]*P[s, v]*P[v, y]; den = zeta*m[y]+bs
                Ga2s += alpha*q*m[y]/den; Gb2 += q*zeta*Wt[v]*(P[v, y]-m[y])/den; Gc2s += q*zeta*Wt[s]*(P[s, y]-m[y])/den
    Ga2 = zeta*(1-zeta)*(alpha*Ga2s - (1-alpha)/(1-zeta+4*bn))
    return np.array([0, 0, Ga2, -alpha**2*Gb2, -alpha*(1-alpha)*Gc2n - alpha**2*Gc2s])
for thp in ([6.0, -300.0, -3.0, 7.0, 4.0], [12.0, -600.0, -3.0, 7.0, 4.0], [12.0, -600.0, -1.0, 2.0, 1.0]):
    thp = np.array(thp)
    e = A.class_eval(P3, alpha, thp, **KWF)['G']; c = perfect_class(thp, alpha, P3)
    print('L6 theta', thp, '\n   engine', e, '\n   closed', c)
# ---- Lemma 7: line theta=(p,a1,0,0,0): G_a2 = -P_a(inf) for every p>0, a1 ; G_b2 closed form at a1=0 ; G_b2/p -> -alpha^3 S
def Pa_inf_class(P, alpha):
    pi = A.stationary(P); bs, bn = A.bias(alpha)
    Gn = alpha/(alpha+1+4*bs); Gs = (pi*alpha*pi/(alpha*pi+bs)).sum()
    return alpha*(1-alpha)*(Gn-Gs)
def Gb2_line(P, alpha, p, a2=0.0):
    k = len(P); pi = A.stationary(P); bs, bn = A.bias(alpha); lam = math.exp(-p)
    na = (1-alpha)*math.exp(a2)/(alpha+(1-alpha)*math.exp(a2))
    K = (1-alpha)*np.eye(k) + alpha*P
    M = (1-lam)*np.linalg.inv(np.eye(k)-lam*K) @ P - np.outer(np.ones(k), pi)
    cov = alpha*pi[:, None]*M                      # Cov_kappa(P(z_k,y), r_k[x]) at (x,y)
    wy = 1/((1-na)*pi+bs)
    return -alpha*(1-na)*alpha*(pi[:, None]*P*cov*wy[None, :]).sum()
def S_class(P, alpha):
    k = len(P); pi = A.stationary(P); bs = 0.01
    Z = np.linalg.inv(np.eye(k)-P+np.outer(np.ones(k), pi)); D = Z-np.eye(k)
    C = ((pi**2)[:, None]*P*D).sum(0)
    return (C/(alpha*pi+bs)).sum()
for al in (0.6, 0.8, 1.0):
    ES = sum(cw[c]*S_class(Pc, al) for c, Pc in enumerate(mats))
    for p in (1.0, 0.1, 0.01, 0.001):
        gb = sum(cw[c]*Gb2_line(Pc, al, p) for c, Pc in enumerate(mats))
        print(f'L7 alpha={al} p={p}: G_b2 closed={gb:.6e}  G_b2/p={gb/p:.6f}  -alpha^3 E[S]={-al**3*ES:.6f}')
for al in (0.2, 0.6, 0.8):
    Pa = sum(cw[c]*Pa_inf_class(Pc, al) for c, Pc in enumerate(mats))
    print(f'L7 alpha={al}: -P_a(inf) = {-Pa:.6f}')
# engine on the line for one class, several p, a1
for (p, a1) in ((1.0, 0.0), (3.0, 0.0), (2.0, -4.0)):
    e = A.class_eval(P3, alpha, np.array([p, a1, 0.0, 0.0, 0.0]), **KWF)['G']
    print(f'L7 class P3 alpha=0.6 theta=({p},{a1},0,0,0): engine G_a2={e[2]:.10f}  -P_a(inf)={-Pa_inf_class(P3, alpha):.10f}'
          + (f'  engine G_b2={e[3]:.10f} closed={Gb2_line(P3, alpha, p):.10f}' if a1 == 0 else ''))
