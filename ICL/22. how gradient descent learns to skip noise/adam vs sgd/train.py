"""
Adam vs plain gradient descent, on the FULL model and on the REDUCED (five-number) model.

  full   every entry of both W_qk matrices is trainable: W1 108x108 + W2 216x216 = 93,312 numbers.
         Same architecture as src/f18.py (strict causal mask, W_ov = I frozen, readout bias), but
         no entry mask: nothing is pinned to zero.
  five   src/five.py: the five numbers p, a1, a2, b2, c2.

Both start at zero, full batch (25,000 training sequences), loss on tokens [50:100).

Units (as in the rest of folder 22): weights are stored RAW, scores divide by sqrt(108); everything
reported is in LOGITS = raw / sqrt(108).
  adam  lr on raw values (lr 1.0 = folder 18/19 convention = 0.096 logits per sign-step)
  sgd   plain GD, no momentum; lr in LOGIT units: each logit moves by -lr * dL/d(logit)

For the full model the five numbers are read off every step as gauge-invariant block contrasts
(see five_from_full); on a five-number embedding they return exactly (p, a1, a2, b2, c2).

Saves <out>/<model>_<opt>_lr<lr>/traj_x_<alpha>.npz with
    theta (S+1,5) five numbers (for full: the read-off), train (S+1,), test at test_steps,
    gnorm (S, 2) gradient norm per layer (full) or |grad| of the five (five: grad (S,5)),
    W1/W2 snapshots at snap_steps (full only).
usage: python train.py --model full --opt adam --lr 1.0 --alphas 0.6 --steps 3000 --device cuda:2
"""
import argparse, os, sys, time
import numpy as np, torch
F22 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(F22, 'src'))
import five as M
import f18

HERE = os.path.dirname(os.path.abspath(__file__))
V, VS, T, D1, D2 = M.V, M.VS, M.T, M.V + M.T, 2 * (M.V + M.T)


def five_from_full(W1, W2, alpha):
    """Read (p, a1, a2, b2, c2) in logits off full raw matrices W1 (108,108), W2 (216,216).

    Only key-dependent contrasts are used, so adding a constant to a query row over a complete key
    group (the exact softmax gauge) does not change them. Query features are averaged over what
    actually occurs: token t with its stationary frequency (alpha/4 signal, (1-alpha)/4 noise),
    position i uniform over the scored window [50,100), and (layer 2) a layer-1 output that is
    one signal state, uniform over the 4.
      p   -slope over distance d=1..5 of the key-position part of the layer-1 score
      a1  layer-1 score of a noise key token minus a signal key token
      a2  same in layer 2
      b2  query token t x key r-slot s: mean(diag) - mean(off-diag) over the 4x4 signal block
      c2  query r-slot x key r-slot:   mean(diag) - mean(off-diag)
    """
    W1 = W1.double() / M.SQ; W2 = W2.double() / M.SQ
    dev = W1.device
    wt = torch.tensor([alpha / 4] * 4 + [(1 - alpha) / 4] * 4, dtype=torch.float64, device=dev)
    I = torch.arange(M.TS, T, device=dev)
    # layer 1: query row vector = token t + position i ; key columns = token k, position j
    q1 = (wt @ W1[:V]).unsqueeze(0) + W1[V + I]                      # (50, 108): avg over tokens
    tokc = q1[:, :V]
    a1 = float((tokc[:, VS:].mean(1) - tokc[:, :VS].mean(1)).mean())
    d = torch.arange(1, 6, device=dev)
    prof = torch.stack([q1[torch.arange(len(I)), V + I - k].mean() for k in d]).cpu().numpy()
    p = -float(np.polyfit(d.cpu().numpy(), prof, 1)[0])
    # layer 2: query row vector = token t + position i + r-slot s (s uniform over signal)
    q2 = ((wt @ W2[:V]).unsqueeze(0) + W2[V + I] + W2[D1:D1 + VS].mean(0, keepdim=True))
    tok2 = q2[:, :V]
    a2 = float((tok2[:, VS:].mean(1) - tok2[:, :VS].mean(1)).mean())
    B = W2[:VS, D1:D1 + VS]; C = W2[D1:D1 + VS, D1:D1 + VS]
    off = lambda X: (X.sum() - X.diagonal().sum()) / (VS * (VS - 1))
    b2 = float(B.diagonal().mean() - off(B)); c2 = float(C.diagonal().mean() - off(C))
    return np.array([p, a1, a2, b2, c2])


def embed_five(theta):
    """five logits -> full raw (W1, W2): used only by the self-check."""
    p, a1, a2, b2, c2 = [float(v) for v in theta]
    W1 = torch.zeros(D1, D1, dtype=torch.float64); W2 = torch.zeros(D2, D2, dtype=torch.float64)
    W1[:V, VS:V] = a1
    i = torch.arange(T).view(-1, 1); j = torch.arange(T).view(1, -1)
    W1[V:, V:] = -p * (i - j).double()
    W2[:V, VS:V] = a2
    W2[:VS, D1:D1 + VS] = b2 * torch.eye(VS)
    W2[D1:D1 + VS, D1:D1 + VS] = c2 * torch.eye(VS)
    return (W1 * M.SQ).float(), (W2 * M.SQ).float()


def selfcheck(dev):
    th = torch.tensor([0.8, -3.0, -2.0, 5.0, 2.5])
    W1, W2 = embed_five(th)
    rec = five_from_full(W1.to(dev), W2.to(dev), 0.6)
    te = M.load(0.6, 'test'); x, y = te['x'][:500].to(dev), te['y'][:500].to(dev)
    with torch.no_grad():
        c5 = float(M.ce(th.to(dev), x, y, 0.6)); cf = float(f18.ce(W1.to(dev), W2.to(dev), x, y, 0.6))
    print('selfcheck: read-off', np.round(rec, 6), 'true', th.numpy(), f'| CE five {c5:.7f} full {cf:.7f}')
    assert np.allclose(rec, th.numpy(), atol=1e-5) and abs(c5 - cf) < 1e-5


def log_grid(S, n=150):
    g = np.unique(np.round(np.logspace(0, np.log10(S), n)).astype(int))
    return np.unique(np.concatenate([[0], g, np.arange(0, S + 1, max(1, S // 60)), [S]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=('full', 'five'), required=True)
    ap.add_argument('--opt', choices=('adam', 'sgd'), required=True)
    ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--alphas', type=float, nargs='+', required=True)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--device', default='cuda:2')
    ap.add_argument('--chunk', type=int, default=2500)
    ap.add_argument('--out', default=os.path.join(HERE, 'runs'))
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--N', type=float, nargs=5, default=None,
                    help='five + sgd only: per-parameter lr = lr / N_k (N_k = effective group size measured '
                         'on the full model by measure_metric.py). Tag gets suffix _precond')
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.selfcheck:
        selfcheck(dev); return
    tag = f'{a.model}_{a.opt}_lr{a.lr:g}' + ('_precond' if a.N else '')
    od = os.path.join(a.out, tag); os.makedirs(od, exist_ok=True)
    S = a.steps; TS_ = log_grid(S); SNAP = log_grid(S, 60)
    for alpha in a.alphas:
        f = os.path.join(od, f'traj_x_{M.afmt(alpha)}.npz')
        if os.path.exists(f):
            print('[skip]', f); continue
        tr, te = M.load(alpha, 'train'), M.load(alpha, 'test')
        xtr, ytr, xte, yte = tr['x'].to(dev), tr['y'].to(dev), te['x'].to(dev), te['y'].to(dev)
        if a.model == 'five':
            params = [torch.nn.Parameter(torch.zeros(5, device=dev))]          # raw
            loss_of = lambda xb, yb, b: M.token_nll(M.forward(params[0] / M.SQ, xb)[:, M.TS:], yb[:, M.TS:], b)
            five_now = lambda: (params[0] / M.SQ).detach().double().cpu().numpy()
        else:
            params = [torch.nn.Parameter(torch.zeros(D1, D1, device=dev)),
                      torch.nn.Parameter(torch.zeros(D2, D2, device=dev))]
            loss_of = lambda xb, yb, b: M.token_nll(f18.forward(params[0], params[1], xb)[:, M.TS:], yb[:, M.TS:], b)
            five_now = lambda: five_from_full(params[0].detach(), params[1].detach(), alpha)
        if a.opt == 'adam':
            opt = torch.optim.Adam(params, lr=a.lr)
        else:   # lr_raw = lr_logit * SQ^2  =>  delta(logit) = -lr_logit * dL/d(logit)
            opt = torch.optim.SGD(params, lr=a.lr * M.SQ ** 2, momentum=0.0)
        if a.N:
            assert a.model == 'five' and a.opt == 'sgd'
            Ninv = torch.tensor([1.0 / n for n in a.N], device=dev)
        b = M.readout_bias(alpha, dev)
        ntr = xtr.shape[0] * (T - M.TS)
        TH = np.zeros((S + 1, 5)); TR = np.full(S + 1, np.nan); TE = np.full(len(TS_), np.nan)
        GN = np.zeros((S, len(params) if a.model == 'full' else 5))
        W1s, W2s = [], []
        t0 = time.time(); ti = 0
        for k in range(S + 1):
            TH[k] = five_now()
            if a.model == 'full' and k in SNAP:
                W1s.append(params[0].detach().cpu().numpy().copy()); W2s.append(params[1].detach().cpu().numpy().copy())
            if ti < len(TS_) and TS_[ti] == k:
                with torch.no_grad():
                    TE[ti] = float(sum(loss_of(xte[i:i + a.chunk], yte[i:i + a.chunk], b).sum()
                                       for i in range(0, xte.shape[0], a.chunk)) / (xte.shape[0] * (T - M.TS)))
                ti += 1
            opt.zero_grad()
            tot = 0.0
            for i in range(0, xtr.shape[0], a.chunk):           # full batch, accumulated per chunk
                L = loss_of(xtr[i:i + a.chunk], ytr[i:i + a.chunk], b).sum() / ntr
                if k < S:
                    L.backward()
                tot += float(L.detach())
            TR[k] = tot
            if k == S:
                break
            if a.model == 'five':
                GN[k] = (params[0].grad * M.SQ).double().cpu().numpy()       # dL/d(logit)
                if a.N:
                    params[0].grad *= Ninv
            else:
                GN[k] = [float((p_.grad * M.SQ).norm()) for p_ in params]
            opt.step()
            if not np.isfinite(tot):
                print(f'  [diverged] {tag} alpha={alpha} step {k}', flush=True); break
            if k in (0, 1, 10) or k % 250 == 0:
                print(f'  {tag} alpha={alpha} step {k:>5} train {tot:.5f} five {np.round(TH[k], 3)} '
                      f'({time.time()-t0:.0f}s)', flush=True)
        extra = dict(W1=np.array(W1s, dtype=np.float32), W2=np.array(W2s, dtype=np.float32),
                     snap_steps=SNAP) if a.model == 'full' else {}
        np.savez(f, theta=TH, train=TR, test=TE, test_steps=TS_, gnorm=GN, alpha=alpha, lr=a.lr,
                 steps=S, opt=a.opt, model=a.model, N=np.array(a.N or []), **extra)
        print(f'[done] {tag} alpha={alpha} train {TR[k]:.5f} five {np.round(TH[k], 3)} '
              f'ideal {M.ideal_ce(alpha):.5f} ({(time.time()-t0)/60:.1f} min) -> {f}', flush=True)


if __name__ == '__main__':
    main()
