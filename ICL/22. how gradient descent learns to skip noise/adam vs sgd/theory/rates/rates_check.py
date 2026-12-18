"""
Numerical check of the rate lemma (rates_lemma.tex).

For every saved weight snapshot of the full-model GD runs (runs/full_sgd_lr30) we recompute the full
gradient G = (G1, G2) (logit units, first NSEQ training sequences, exactly as measure_metric.py) and

  * the GAUGE IDENTITY: every query row of G has zero sum over every complete key group
    (token columns, position columns, r columns)                         -> max |row sum| / max |G|
  * b2, c2: N = 3 / (1 + rho/4),  rho = S_noise / tr  (exact identity)    vs  N measured = g / R(G)
  * a2:     N = 2 / (sum_t pi_t kappa_t + 1/|I| + mu_sig/4)   (exact)     and its mean-field value
            2 / (sum_t pi_t^2 + 1/|I| + m_r/4)  (kappa_t -> pi_t, mu_sig -> mean signal mass of r)
  * a1:     N = 2 / (sum_t pi_t kappa_t + phi/|I|)  (exact)               and mean-field 2/(sum pi^2 + phi/|I|)
  * p:      g_p, R_p split into its position-row and token-row parts.

Writes rates_check.json next to this file.   usage: python rates_check.py cuda:0
"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
AVS = os.path.dirname(os.path.dirname(HERE))                    # adam vs sgd/
sys.path.insert(0, AVS); sys.path.insert(0, os.path.join(os.path.dirname(AVS), 'src'))
import five as M, f18
from train import five_from_full, embed_five

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
NSEQ = 5000
V, VS, T, D1 = M.V, M.VS, M.T, M.V + M.T
I = np.arange(M.TS, T)
RUN = os.path.join(AVS, 'runs', 'full_sgd_lr30')

E = []
for k in range(5):
    e = torch.zeros(5); e[k] = 1.0
    W1, W2 = embed_five(e)
    E.append(((W1 / M.SQ).double().to(dev), (W2 / M.SQ).double().to(dev)))


def analyse(G1, G2, alpha, msig):
    """G1 (108,108), G2 (216,216) float64 gradients in logits. msig = mean signal mass of r on window."""
    pi = np.array([alpha / 4] * 4 + [(1 - alpha) / 4] * 4)
    out = {}
    g = np.array([float((G1 * E[k][0]).sum() + (G2 * E[k][1]).sum()) for k in range(5)])
    R = five_from_full(G1 * M.SQ, G2 * M.SQ, alpha)
    with np.errstate(divide='ignore', invalid='ignore'):
        out['N_meas'] = (g / R).tolist()
    out['g'] = g.tolist(); out['R'] = R.tolist()
    # ---- gauge identity: row sums over complete key groups
    gm = max(float(G1.abs().max()), float(G2.abs().max()))
    rs = [G1[:, :V].sum(1), G1[:, V:D1].sum(1), G2[:, :V].sum(1), G2[:, V:D1].sum(1), G2[:, D1:D1 + V].sum(1)]
    out['gauge_rel'] = max(float(r.abs().max()) for r in rs) / gm
    # ---- b2, c2
    for name, rows in (('b2', slice(0, VS)), ('c2', slice(D1, D1 + VS))):
        Bk = G2[rows, D1:D1 + VS]; tr = float(Bk.diagonal().sum())
        Sn = float(G2[rows, D1 + VS:D1 + V].sum())
        out[f'{name}_tr'] = tr; out[f'{name}_Snoise'] = Sn
        out[f'{name}_N_formula'] = 3.0 / (1.0 + Sn / (4 * tr))
    # ---- a2 (layer 2: query rows = token 0..7, position 8..107, r 108..115)
    nz = lambda Gm, rows: Gm[rows, VS:V].sum(1).cpu().numpy()          # noise-key push per row
    tok = nz(G2, slice(0, V)); pos = nz(G2, slice(V, D1)); rr = nz(G2, slice(D1, D1 + V))
    Ntot = tok.sum()
    kap = tok / Ntot; lam = pos / Ntot; mu = rr / Ntot
    out['a2_shares_sum'] = [float(kap.sum()), float(lam[I].sum()), float(lam.sum()), float(mu.sum())]
    out['a2_kappa'] = kap.tolist(); out['a2_mu_sig'] = float(mu[:VS].sum())
    out['a2_N_exact'] = 2.0 / (float(pi @ kap) + float(lam[I].mean()) + float(mu[:VS].mean()))
    out['a2_N_mf'] = 2.0 / (float(pi @ pi) + 1.0 / len(I) + msig / 4)
    # ---- a1 (layer 1: query rows = token 0..7, position 8..107)
    tok = nz(G1, slice(0, V)); pos = nz(G1, slice(V, D1)); Ntot = tok.sum()
    kap = tok / Ntot; lam = pos / Ntot; phi = float(lam[I].sum())
    out['a1_kappa'] = kap.tolist(); out['a1_phi'] = phi; out['a1_shares_sum'] = [float(kap.sum()), float(lam.sum())]
    out['a1_N_exact'] = 2.0 / (float(pi @ kap) + phi / len(I))
    out['a1_N_mf'] = 2.0 / (float(pi @ pi) + phi / len(I))
    # ---- p: split the read-off into position-row and token-row parts
    d = np.arange(1, 6); w = (d - 3) / 10.0                           # LS slope weights
    P = G1[V:D1, V:D1].cpu().numpy(); Tk = (torch.tensor(pi, device=dev) @ G1[:V, V:D1]).cpu().numpy()
    prof_pos = np.array([P[I, I - k].mean() for k in d]); prof_tok = np.array([Tk[I - k].mean() for k in d])
    out['p_R_pos'] = float(-(w @ prof_pos)); out['p_R_tok'] = float(-(w @ prof_tok))
    out['p_profile_pos'] = prof_pos.tolist()
    return out


def grads(W1, W2, x, y, alpha):
    w1 = W1.clone().double().requires_grad_(True); w2 = W2.clone().double().requires_grad_(True)
    L = f18.ce((w1 * M.SQ).float(), (w2 * M.SQ).float(), x, y, alpha)
    g1, g2 = torch.autograd.grad(L, (w1, w2))
    with torch.no_grad():
        msig = 0.0
        for i in range(0, x.shape[0], 2500):
            _, P = f18.forward((W1 * M.SQ).float(), (W2 * M.SQ).float(), x[i:i + 2500], parts=True)
            msig += float(P['r'][:, M.TS:, :VS].sum(-1).sum())
        msig /= x.shape[0] * len(I)
    return g1.double(), g2.double(), msig


if __name__ == '__main__':
    res = {}
    for a in (0.4, 0.6, 0.8, 1.0):
        dd = np.load(os.path.join(RUN, f'traj_x_{M.afmt(a)}.npz'))
        tr = M.load(a, 'train'); x, y = tr['x'][:NSEQ].to(dev), tr['y'][:NSEQ].to(dev)
        rows = []
        for s, W1r, W2r in zip(dd['snap_steps'], dd['W1'], dd['W2']):
            if s == 0:
                continue
            W1 = torch.tensor(W1r / M.SQ, device=dev, dtype=torch.float64)
            W2 = torch.tensor(W2r / M.SQ, device=dev, dtype=torch.float64)
            G1, G2, msig = grads(W1, W2, x, y, a)
            r = analyse(G1, G2, a, msig); r['step'] = int(s); r['msig'] = msig
            rows.append(r)
            if s in (1, 10, 100, 1000) or s == dd['snap_steps'][-1]:
                print(f'a={a} step {s:5d} gauge {r["gauge_rel"]:.1e} | N meas', np.round(r['N_meas'], 2),
                      f'| b2 {r["b2_N_formula"]:.3f} c2 {r["c2_N_formula"]:.3f}',
                      f'| a2 exact {r["a2_N_exact"]:.3f} mf {r["a2_N_mf"]:.3f}',
                      f'| a1 exact {r["a1_N_exact"]:.3f} mf {r["a1_N_mf"]:.3f} phi {r["a1_phi"]:.3f}',
                      f'| p R_pos {r["p_R_pos"]:.2e} R_tok {r["p_R_tok"]:.2e}', flush=True)
        res[str(a)] = rows
    json.dump(res, open(os.path.join(HERE, 'rates_check.json'), 'w'))
