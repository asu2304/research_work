"""Scratch: T-scaling of the recency c2 route split (key term vs query term) and of the veto split
(main part -(1-a)P_b, -2(1-a)P_c vs the fluctuation remainders). Fresh samples, CPU."""
import importlib.util, json, math, os, sys
import numpy as np, torch
torch.set_num_threads(4)
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
sys.path.insert(0, os.path.join(F22, 'src')); import five as M
spec = importlib.util.spec_from_file_location('gen14', os.path.join(M.ICL, '14. elimination final convergence confusion', 'data_generation.py'))
gen14 = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen14)
VS = M.VS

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
    out = torch.zeros(B, 7, dtype=torch.double)
    for i in range(TS, T):
        sig = (x[:, i] < VS).double()
        fy = h[:, i].gather(1, y[:, i:i + 1]).squeeze(1)
        w = 1.0 / (fy + b[y[:, i]])
        hit = (x[:, :i] == y[:, i:i + 1]).double()
        cv = lambda phi: ((hit - fy.unsqueeze(1)) * phi).mean(1)
        v = x[:, i].clamp_max(VS - 1).view(-1, 1, 1).expand(-1, i, 1)
        hx = h[:, :i].gather(2, v).squeeze(-1); rx = rec[:, :i].gather(2, v).squeeze(-1)
        hh = (hS[:, :i] * hS[:, i:i + 1]).sum(-1)
        rq = (hS[:, :i] * rS[:, i:i + 1]).sum(-1); rk = (rS[:, :i] * hS[:, i:i + 1]).sum(-1)
        out[:, 0] += w * sig * cv(rx)
        out[:, 1] += w * sig * cv(-nub[:, :i] * hx)
        out[:, 2] += w * cv(rk)
        out[:, 3] += w * cv(rq)
        out[:, 4] += w * cv(-(nub[:, i:i + 1] + nub[:, :i]) * hh)
        out[:, 5] += w * sig * cv(hx)
        out[:, 6] += w * cv(hh)
    return out / (T - TS)

res = []
for a in (0.2, 0.6, 0.8):   # the run quoted used (0.2,) then (0.6, 0.8)
    for T, n in ((100, 16000), (200, 16000), (400, 10000), (800, 6000)):
        rng = np.random.default_rng(777_000 + int(a * 100) * 10_000 + T)
        vals = []
        for _ in range(n // 2000):
            x, y, _, _ = gen14.generate_dataset(2000, T, a, 4, 8, rng)
            vals.append(channels(x, y, a))
        V_ = torch.cat(vals)
        # derived per-sequence: veto fluctuation parts
        Fb = V_[:, 1] + (1 - a) * V_[:, 5]          # -U_a1 - ( -(1-a) P_b )
        Fc = V_[:, 4] + 2 * (1 - a) * V_[:, 6]      # -W_a1 - ( -2(1-a) P_c )
        V2 = torch.cat([V_, Fb[:, None], Fc[:, None]], 1)
        m = V2.mean(0).numpy(); se = (V2.std(0) / math.sqrt(V2.shape[0])).numpy()
        names = ['-U_p', '-U_a1', '-W_p_key', '-W_p_query', '-W_a1', 'P_b', 'P_c', 'F_b', 'F_c']
        res.append(dict(alpha=a, T=T, n=n, mean=dict(zip(names, m.tolist())), se=dict(zip(names, se.tolist()))))
        print(f"a={a} T={T}: " + ' '.join(f"{k} {mm:+.3e}({s:.0e})" for k, mm, s in zip(names, m, se)), flush=True)
        json.dump(res, open(os.path.expanduser('~/.cache/ashu_tmp/skipdir/split_T_b.json'), 'w'), indent=1)
