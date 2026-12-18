"""
T-dependence of N_p at the start of layer-1 formation (W1 = 0: layer-1 attention uniform over j < i).

For context length T' the sequences are truncated to their first T' tokens and the loss is scored on
[T'/2, T') (the same 'second half' convention as T = 100). Layer 2 is the five-number embedding of
(0, 0, a2, b2, c2) taken from full GD's read-off after its first step (layer 1 is still exactly zero
there, by gating). We compute G1 = dL/dW1 (logits) and

    g_p   = <G1, E_p>,  E_p = -(i-j) on the position block            (= dL/dp of the five-number model)
    R_p   = read-off of G1: -LS slope over d = 1..5 of the key-position part of the layer-1 score,
            averaged over query positions in [T'/2, T') and query tokens with weights pi_t
    N_p   = g_p / R_p                 prediction: N_p / T'^2 = const(alpha)

and the gauge-fixed projection constant ||E_p_bar||^2 = sum_{i=1}^{T'-1} i (i^2 - 1) / 12 (prop. to T'^4).
Writes p_scaling.json.   usage: python p_scaling.py cuda:0 [alphas...]  (extra alphas -> p_scaling_<alphas>.json)
"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
AVS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, AVS); sys.path.insert(0, os.path.join(os.path.dirname(AVS), 'src'))
import five as M, f18
from train import embed_five

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
NSEQ = 10000
V, VS, T, D1 = M.V, M.VS, M.T, M.V + M.T
Ep = None


def Np_at(W2, x, y, alpha, Tp):
    xs, ys = x[:, :Tp], y[:, :Tp]
    ts = Tp // 2
    b = M.readout_bias(alpha, dev)
    w1 = torch.zeros(D1, D1, device=dev, dtype=torch.float64, requires_grad=True)   # logits
    n = xs.shape[0] * (Tp - ts); L = 0.0
    for i in range(0, xs.shape[0], 2500):
        f = f18.forward((w1 * M.SQ).float(), W2, xs[i:i + 2500])
        L = L + M.token_nll(f[:, ts:], ys[i:i + 2500, ts:], b).sum()
    G1, = torch.autograd.grad(L / n, w1)
    G1 = G1.double()
    i = torch.arange(T, device=dev).view(-1, 1).double(); j = torch.arange(T, device=dev).view(1, -1).double()
    g_p = float(-(G1[V:, V:] * (i - j)).sum())
    pi = torch.tensor([alpha / 4] * 4 + [(1 - alpha) / 4] * 4, device=dev, dtype=torch.float64)
    I = np.arange(ts, Tp); d = np.arange(1, 6); w = (d - 3) / 10.0
    P = G1[V:, V:].cpu().numpy(); Tk = (pi @ G1[:V, V:]).cpu().numpy()
    prof_pos = np.array([P[I, I - k].mean() for k in d]); prof_tok = np.array([Tk[I - k].mean() for k in d])
    Rpos, Rtok = float(-(w @ prof_pos)), float(-(w @ prof_tok))
    # per-query first moment and near-field profile (for the uniform-attention picture)
    return dict(T=Tp, g_p=g_p, R_pos=Rpos, R_tok=Rtok, N_p=g_p / (Rpos + Rtok), N_p_posonly=g_p / Rpos,
                proj=float(sum(k * (k * k - 1) / 12 for k in range(1, Tp))))


if __name__ == '__main__':
    out = {}
    RUN = os.path.join(AVS, 'runs', 'full_sgd_lr30')
    ALS = [float(v) for v in sys.argv[2:]] or [0.6, 0.8, 1.0]
    for a in ALS:
        th1 = np.load(os.path.join(RUN, f'traj_x_{M.afmt(a)}.npz'))['theta'][1]
        tr = M.load(a, 'train'); x, y = tr['x'][:NSEQ].to(dev), tr['y'][:NSEQ].to(dev)
        rows = []
        for scale in (1.0, 10.0):
            th = np.array([0, 0, th1[2], th1[3], th1[4]]) * scale
            _, W2 = embed_five(torch.tensor(th)); W2 = W2.to(dev)
            for Tp in (40, 50, 60, 70, 80, 90, 100):
                r = Np_at(W2, x, y, a, Tp); r['scale'] = scale; r['theta2'] = th.tolist(); rows.append(r)
                print(f'a={a} scale {scale:4.0f} T={Tp:3d} N_p {r["N_p"]:10.1f}  N_p/T^2 {r["N_p"]/Tp**2:7.3f} '
                      f'(pos-only {r["N_p_posonly"]/Tp**2:7.3f})  R_tok/R_pos {r["R_tok"]/r["R_pos"]:+.3f}  '
                      f'proj {r["proj"]:.3e}', flush=True)
        out[str(a)] = rows
    fn = 'p_scaling.json' if len(sys.argv) <= 2 else 'p_scaling_' + '_'.join(sys.argv[2:]) + '.json'
    json.dump(out, open(os.path.join(HERE, fn), 'w'), indent=1)
