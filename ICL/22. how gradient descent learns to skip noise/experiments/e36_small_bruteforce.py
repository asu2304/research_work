"""
E36 small -- machine-precision check of the exact moment DP (e36_small_engine.run) by brute force:
at small T every sequence x_0..x_T (8^(T+1) of them) is enumerated with its exact probability, the
expected loss E[L](theta) = sum_x P(x) L(x; theta) is a deterministic function of theta, and torch
autograd gives its exact gradient and Hessian at theta0 = (p,0,0,0,0).  The model is the sim agent's
seq_losses (= src/five.py generalised to any T).

Usage: python e36_small_bruteforce.py [T]      (default T = 5; 8^6 = 262144 sequences per table)
"""
import itertools, os, sys, json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e36_small_engine as E


def seq_losses(TH, x, alpha):
    """plain softmax version of the model (twice differentiable; e36_sim_grad's logcumsumexp with
    -1e30 fill gives nan Hessians).  TH (B,5) but only TH[0] is used (shared theta)."""
    th = TH[0]
    p, a1, a2, b2, c2 = th[0], th[1], th[2], th[3], th[4]
    B, T1 = x.shape; T = T1 - 1; TS = T // 2
    xs, y = x[:, :T], x[:, TS + 1:T + 1]
    oh = torch.nn.functional.one_hot(xs, 8).to(DT)
    nu = (xs >= 4).to(DT)
    i = torch.arange(T).view(-1, 1); j = torch.arange(T).view(1, -1)
    mask = torch.where(j < i, 0.0, float('-inf')).to(DT); mask[0, 0] = 0.0
    dist = (i - j).clamp_min(0).to(DT)
    s1 = -p * dist.unsqueeze(0) + a1 * nu.unsqueeze(1)
    r = torch.softmax(s1 + mask, -1) @ oh
    rs = r[..., :4]
    s2 = a2 * nu.unsqueeze(1) + b2 * (oh[..., :4] @ rs.transpose(1, 2)) + c2 * (rs @ rs.transpose(1, 2))
    f = torch.softmax(s2 + mask, -1) @ oh
    b = torch.full((8,), 0.01, dtype=DT); b[4:] = 1e-9 if alpha >= 1 else (1 - alpha) * 1.04 / (4 * alpha)
    q = (f + b) / (f + b).sum(-1, keepdim=True)
    nll = -torch.log(q[:, TS:].gather(-1, y.unsqueeze(-1)).squeeze(-1))
    return nll.mean(1)

torch.set_num_threads(4)
DT = torch.float64


def seq_probs(tab, alpha, T):
    """all sequences of length T+1 with probabilities under the folder-14 law, table tab (4,2)"""
    P = E.Pmat(tab)
    seqs = np.array(list(itertools.product(range(8), repeat=T + 1)))
    prob = np.ones(len(seqs))
    state = np.full(len(seqs), -1)
    for t in range(T + 1):
        x = seqs[:, t]
        sig = x < 4
        row = np.where(state[:, None] < 0, 0.25, P[np.maximum(state, 0)])          # (n,4)
        ps = alpha * row[np.arange(len(seqs)), np.minimum(x, 3)]
        prob *= np.where(sig, ps, (1 - alpha) / 4)
        state = np.where(sig, x, state)
    keep = prob > 0
    return seqs[keep], prob[keep]


def exact_GH(tab, alpha, T, p, a2=0.0):
    x, pr = seq_probs(tab, alpha, T)
    xt = torch.as_tensor(x)
    prt = torch.as_tensor(pr, dtype=DT)

    def EL(th):
        TH = th.unsqueeze(0).expand(len(x), 5)
        return (prt * seq_losses(TH, xt, alpha)).sum()

    th0 = torch.tensor([p, 0, a2, 0, 0], dtype=DT)
    g = torch.autograd.functional.jacobian(EL, th0)
    H = torch.autograd.functional.hessian(EL, th0)
    return g.numpy(), H.numpy(), float(EL(th0)), float(prt.sum())


def exact_T3(tab, alpha, T, p):
    """third-derivative tensor of E[L] at (p,0,0,0,0) by nested autograd"""
    x, pr = seq_probs(tab, alpha, T)
    xt = torch.as_tensor(x)
    prt = torch.as_tensor(pr, dtype=DT)
    def EL(th):
        return (prt * seq_losses(th.unsqueeze(0).expand(len(x), 5), xt, alpha)).sum()
    def Hf(th):
        return torch.autograd.functional.hessian(EL, th, create_graph=True)
    th0 = torch.tensor([p, 0, 0, 0, 0], dtype=DT)
    return torch.autograd.functional.jacobian(Hf, th0).numpy()        # [i,j,l]


def check_second(T=4):
    import e36_small_engine2 as E2
    reps, sizes = E.orbits()
    I = dict(p=0, a=1, b=3, c=4)
    out = []
    for alpha in (0.6, 1.0):
        for p in (0.0, 0.5):
            for ti in (5, 40):
                tab = reps[ti]
                T3 = exact_T3(tab, alpha, T, p)
                r = E2.run(p, 0.0, alpha, T=T, TS=T // 2, tables=tab[None], cheap='second', MJ=0)
                worst = 0.0
                for e, val in r['T'].items():
                    i, j, l = (I[c] for c in e[2:])
                    worst = max(worst, abs(val[0] - T3[i, j, l]))
                scale = max(abs(T3[I[e[2]], I[e[3]], I[e[4]]]) for e in r['T'])
                print(f'[second] alpha {alpha} p {p} table {ti}: max|dT| {worst:.2e}  (max|T| {scale:.2e})', flush=True)
                out.append(dict(alpha=alpha, p=p, table=int(ti), dT=float(worst), Tmax=float(scale)))
    json.dump(out, open(os.path.join(HERE, '..', 'runs', 'e36_field', 'small', f'bruteforce_second_T{T}.json'), 'w'), indent=1)


def check_engine2(T=5, MJ=12):
    import e36_small_engine2 as E2
    reps, sizes = E.orbits()
    out = []
    for alpha in (0.6, 0.3):
        for p, a2 in ((0.3, -0.5), (0.0, -1.0)):
            for ti in (5, 40):
                tab = reps[ti]
                g, H, L, mass = exact_GH(tab, alpha, T, p, a2)
                r = E2.run(p, a2, alpha, T=T, TS=T // 2, tables=tab[None], cheap=False, MJ=MJ)
                ok = ~np.isnan(r['H'][0])
                dG = np.abs(r['G'][0] - g).max(); dH = np.abs(r['H'][0] - H)[ok].max(); dL = abs(r['L'][0] - L)
                print(f'[engine2 MJ={MJ}] alpha {alpha} p {p} a2 {a2} table {ti}: max|dG| {dG:.2e} (|G| {np.abs(g).max():.2e})'
                      f'  max|dH| {dH:.2e} (|H| {np.abs(H).max():.2e})  |dL| {dL:.1e}  trunc est G {np.abs(r["trunc_G"]).max():.1e}',
                      flush=True)
                out.append(dict(alpha=alpha, p=p, a2=a2, table=int(ti), dG=float(dG), dH=float(dH), dL=float(dL)))
    json.dump(out, open(os.path.join(HERE, '..', 'runs', 'e36_field', 'small', f'bruteforce_engine2_T{T}.json'), 'w'), indent=1)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'second':
        check_second(int(sys.argv[2]))
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == 'engine2':
        check_engine2(int(sys.argv[2]), int(sys.argv[3]))
        sys.exit()
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    reps, sizes = E.orbits()
    out = []
    for alpha in (0.6, 0.85):
        for p in (0.0, 0.4):
            for ti in (0, 17, 40):
                tab = reps[ti]
                g, H, L, mass = exact_GH(tab, alpha, T, p)
                r = E.run(p, alpha, T=T, TS=T // 2, tables=tab[None])
                dG = np.abs(r['G'][0] - g).max(); dH = np.abs(r['H'][0] - H).max(); dL = abs(r['L'][0] - L)
                print(f'alpha {alpha} p {p} table {ti}: mass {mass:.12f}  max|dG| {dG:.2e} (|G| {np.abs(g).max():.2e})  '
                      f'max|dH| {dH:.2e} (|H| {np.abs(H).max():.2e})  |dL| {dL:.1e}', flush=True)
                out.append(dict(alpha=alpha, p=p, table=int(ti), dG=float(dG), dH=float(dH), dL=float(dL),
                                Hmax=float(np.abs(H).max()), H_brute=H.tolist(), H_dp=r['H'][0].tolist()))
    os.makedirs(os.path.join(HERE, '..', 'runs', 'e36_field', 'small'), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, '..', 'runs', 'e36_field', 'small', f'bruteforce_T{T}.json'), 'w'), indent=1)
