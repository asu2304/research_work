"""E37: re-measure the alpha 'phase transition' claimed in CLAUDE.md sec 2 / 10.4.

Read-only on folder 6 checkpoints (V=20, T=200, softmax gd and minimal-MLP models).
For every scored position t in [100,200): state s_t = last signal token at or before t,
d = number of noise tokens since that signal token (d=0: current token is signal).
Only positions where BOTH true successors of s_t already appeared after s_t earlier in the
context are kept (so a perfect context reader is always right there).
Metric: wrong = argmax over the 10 SIGNAL logits is not a true successor of s_t.
Also: succ_mass = p(true successors) / p(all signal tokens).
"""
import os, sys, json
os.environ.setdefault('TMPDIR', os.path.expanduser('~/.cache/ashu_tmp'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(4)

F6 = '/home/hariguru/ashutosh/ICL/6. understanding what gradient descent is firuring out'
OUT = os.path.join(os.path.dirname(__file__), '..', 'runs', 'e37_postnoise_failure.json')
VS, V, T = 10, 20, 200
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000


class Block(nn.Module):
    def __init__(s, i, o):
        super().__init__(); s.o = o
        s.W_q, s.W_k, s.W_v = (nn.Linear(i, o, bias=False) for _ in range(3))
        s.W_o = nn.Linear(o, o, bias=False)
    def forward(s, x, m):
        sc = s.W_q(x) @ s.W_k(x).transpose(1, 2) / s.o ** 0.5 + m
        return torch.cat([x, s.W_o(F.softmax(sc, -1) @ s.W_v(x))], -1)


class Model(nn.Module):
    def __init__(s, mlp):
        super().__init__(); d = 220
        s.layer1, s.layer2 = Block(V + T, d), Block(V + T + d, d)
        s.fc_out = nn.Linear(V + T + 2 * d, V)
        s.mlp = mlp
        if mlp:
            s.ff1, s.ff2 = nn.Linear(660, 128), nn.Linear(128, 660)
    def forward(s, x):
        B, L = x.shape
        z = torch.cat([F.one_hot(x, V).float(),
                       torch.eye(T)[:L].unsqueeze(0).expand(B, -1, -1)], -1)
        m = torch.triu(torch.full((L, L), float('-inf')), 1)
        z = s.layer2(s.layer1(z, m), m)
        if s.mlp:
            z = z + s.ff2(F.gelu(s.ff1(z)))
        return s.fc_out(z)


def positions(x, trans):
    """state, d, learnable mask for t in [100,200)."""
    n = x.shape[0]
    st = np.full((n, T), -1); d = np.zeros((n, T), int)
    seen = np.zeros((n, VS, VS), bool)          # seen[i, s, w]: transition s->w observed
    learn = np.zeros((n, T), bool)
    cur = np.full(n, -1); dd = np.zeros(n, int); prev_sig = np.full(n, -1)
    for t in range(T):
        tok = x[:, t]
        sig = tok < VS
        # transition prev_sig -> tok observed when tok is signal
        ok = sig & (prev_sig >= 0)
        seen[np.where(ok)[0], prev_sig[ok], tok[ok]] = True
        cur = np.where(sig, tok, cur); dd = np.where(sig, 0, dd + 1)
        prev_sig = np.where(sig, tok, prev_sig)
        st[:, t] = cur; d[:, t] = dd
        for i in range(n):
            if cur[i] >= 0:
                a, b = trans[i][cur[i]]
                learn[i, t] = seen[i, cur[i], a] and seen[i, cur[i], b]
    return st, d, learn


def main():
    res = {}
    for kind, fname in [('gd', 'model_x_{}.pth'), ('mlp', 'model_mlp_x_{}.pth')]:
        res[kind] = {}
        for a in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            blob = torch.load(f'{F6}/dataset/test/data_x_{a}.pt', weights_only=False)
            x = blob['x'][:N]; trans = blob['transitions'][:N]
            m = Model(kind == 'mlp')
            m.load_state_dict(torch.load(f'{F6}/models/' + fname.format(a), map_location='cpu'))
            m.eval()
            with torch.no_grad():
                lg = torch.cat([m(x[i:i + 100]) for i in range(0, N, 100)])
            p = F.softmax(lg, -1).numpy()
            xn = x.numpy(); st, d, learn = positions(xn, trans)
            succ = np.zeros((N, T, VS), bool)
            for i in range(N):
                tb = np.array([trans[i][s] for s in range(VS)])
                ok = st[i] >= 0
                succ[i, ok, tb[st[i, ok], 0]] = True
                succ[i, ok, tb[st[i, ok], 1]] = True
            ps = p[:, :, :VS]
            arg = ps.argmax(-1)
            wrong = ~np.take_along_axis(succ, arg[..., None], -1)[..., 0]
            smass = (ps * succ).sum(-1) / ps.sum(-1)
            win = np.zeros((N, T), bool); win[:, 100:] = True
            row = {}
            for name, sel in [('d0', d == 0), ('d1', d == 1), ('d2', d == 2), ('d3+', d >= 3), ('noise_all', d >= 1)]:
                k = win & learn & sel & (st >= 0)
                row[name] = dict(n=int(k.sum()), wrong=float(wrong[k].mean()) if k.any() else None,
                                 succ_mass=float(smass[k].mean()) if k.any() else None)
            res[kind][str(a)] = row
            print(kind, a, '  '.join(f"{nm}: wrong={r['wrong']:.3f} mass={r['succ_mass']:.3f} (n={r['n']})"
                                    for nm, r in row.items() if r['n']), flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    main()
