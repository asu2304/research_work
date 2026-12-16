"""
E36 sim -- ground-truth EXPECTED gradient E[dL/dtheta] of the five-number model (src/five.py) at
arbitrary theta, alpha and sequence length T, by stratified simulation.

Model: identical to five.forward, generalised to any T (window of queries i in [T/2, T), target
x_{i+1}, tokens x_0..x_T from e34.generate).  Two exact rewrites make it cheap:
  * layer 1:  s1(t,k) = -p(t-k) + a1 nu_k ; the -p t part is constant along a softmax row, so
        r_t = sum_{k<t} e^{p k + a1 nu_k} e_{x_k} / sum_{k<t} e^{p k + a1 nu_k}
    computed with logcumsumexp over k, separately per token value (O(T) per sequence, stable).
    r_0 = e_{x_0} (position 0 attends to itself).
  * layer 2 is evaluated only for the scored query rows i in [T/2, T).
PER-SEQUENCE gradients in ONE backward pass: every sequence gets its own copy theta_n of theta
(a (B,5) leaf); d(sum_n L_n)/d theta_n = dL_n/dtheta.
Stratification: N = 1296*k sequences, table n % 1296 for sequence n, so every table occurs exactly k
times.  Saved per table: count, sum g, sum g^2, sum L.  Reported mean = table-average, s.e. =
sqrt( sum_tab var_tab / n_tab ) / 1296  (stratified).

Usage:
  python e36_sim_grad.py check                 # validation vs five.ce / e35 pulls / gating / alpha=1
  python e36_sim_grad.py run GROUP K [DEV] [ids...]   # GROUP in traj,random,tsweep ; K tables reps per pass
       repeated invocations ACCUMULATE into pertable_<id>.npz (different seeds), results.json updated.
"""
import os, sys, json, math, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from e34_formula_vs_simulation import generate, TABLES   # noqa: E402

F22 = os.path.abspath(os.path.join(HERE, '..'))
OUT = os.path.join(F22, 'runs', 'e36_field', 'sim')
NT = len(TABLES)                                  # 1296
B_SIG = 0.01
NEG = -1e30


def bias_t(alpha, dev, dt):
    b = torch.full((8,), B_SIG, dtype=dt, device=dev)
    b[4:] = 1e-9 if alpha >= 1.0 else (1 - alpha) * (1 + 4 * B_SIG) / (4 * alpha)
    return b


def seq_losses(TH, x, alpha):
    """TH: (B,5) per-sequence theta (logits p,a1,a2,b2,c2).  x: (B, T+1) long tokens.
    Returns per-sequence loss L_n = mean_{i in [T/2,T)} -log q_i[x_{i+1}]  (B,)."""
    dt, dev = TH.dtype, TH.device
    B, T1 = x.shape; T = T1 - 1; TS = T // 2
    xs, y = x[:, :T], x[:, TS + 1:T + 1]
    p, a1, a2, b2, c2 = [TH[:, k] for k in range(5)]
    oh = torch.nn.functional.one_hot(xs, 8).to(dt)                     # (B,T,8)
    nu = (xs >= 4).to(dt)                                              # (B,T)
    k = torch.arange(T, device=dev, dtype=dt)
    # ---- layer 1 (exact, O(T)):  log-weights of key k
    lw = p[:, None] * k[None, :] + a1[:, None] * nu                    # (B,T)
    lwv = torch.where(oh.bool(), lw.unsqueeze(-1), torch.full_like(oh, NEG))   # (B,T,8)
    lnum = torch.logcumsumexp(lwv, dim=1)                              # incl. k<=t
    lden = torch.logcumsumexp(lw, dim=1)
    rr = torch.exp(lnum - lden.unsqueeze(-1))                          # r over k<=t  -> shift by 1
    r = torch.cat([oh[:, :1], rr[:, :-1]], dim=1)                      # r_0 = e_{x0}; r_t uses k<t
    rs = r[..., :4]
    # ---- layer 2 on query rows i in [TS, T)
    rq = rs[:, TS:]                                                    # (B,Q,4)
    qtok = oh[:, TS:, :4]
    u = b2[:, None, None] * qtok + c2[:, None, None] * rq              # query vector u_i
    s2 = a2[:, None, None] * nu[:, None, :] + u @ rs.transpose(1, 2)   # (B,Q,T)
    Q = T - TS
    jj = torch.arange(T, device=dev)[None, :]
    ii = torch.arange(TS, T, device=dev)[:, None]
    mask = torch.where(jj < ii, 0.0, float('-inf')).to(dt)             # strict causal (TS>=1)
    A2 = torch.softmax(s2 + mask, dim=-1)
    f = A2 @ oh                                                        # (B,Q,8)
    q = f + bias_t(alpha, dev, dt)
    q = q / q.sum(-1, keepdim=True)
    nll = -torch.log(q.gather(-1, y.unsqueeze(-1)).squeeze(-1).clamp_min(1e-30))
    return nll.mean(1)


def per_seq_grad(theta, x, alpha, dev, dt=torch.float64):
    xt = torch.as_tensor(x, device=dev)
    TH = torch.as_tensor(np.asarray(theta, float), dtype=dt, device=dev).expand(xt.shape[0], 5).clone()
    TH.requires_grad_(True)
    L = seq_losses(TH, xt, alpha)
    L.sum().backward()
    return TH.grad.detach().cpu().numpy(), L.detach().cpu().numpy()


def batch_size(T):
    # float64, layer-2 (B,T/2,T) tensors ~10 live copies:  keep < ~3 GB
    return int(max(8, min(20000, 3e9 / (10 * 8 * (T // 2) * T))))


def simulate(theta, alpha, T, K, seed, dev, acc=None):
    """K stratified passes over all 1296 tables. acc: dict of running per-table sums."""
    if acc is None:
        acc = dict(cnt=np.zeros(NT), sg=np.zeros((NT, 5)), sg2=np.zeros((NT, 5)), sl=np.zeros(NT), sl2=np.zeros(NT))
    rng = np.random.default_rng(seed)
    bs = batch_size(T)
    tid_all = np.tile(np.arange(NT), K)
    for s in range(0, len(tid_all), bs):
        tid = tid_all[s:s + bs]
        x = generate(len(tid), T, alpha, rng, tables=TABLES[tid])
        g, L = per_seq_grad(theta, x, alpha, dev)
        np.add.at(acc['cnt'], tid, 1)
        np.add.at(acc['sg'], tid, g)
        np.add.at(acc['sg2'], tid, g * g)
        np.add.at(acc['sl'], tid, L)
        np.add.at(acc['sl2'], tid, L * L)
    return acc


def summarize(acc):
    n = acc['cnt'][:, None]
    mt = acc['sg'] / n                                   # per-table mean
    vt = (acc['sg2'] / n - mt ** 2) * n / np.maximum(n - 1, 1)   # unbiased per-table variance
    mean = mt.mean(0)
    se = np.sqrt((vt / n).sum(0)) / NT
    lm = acc['sl'] / acc['cnt']
    lv = (acc['sl2'] / acc['cnt'] - lm ** 2) * acc['cnt'] / np.maximum(acc['cnt'] - 1, 1)
    return mean, se, float(lm.mean()), float(np.sqrt((lv / acc['cnt']).sum()) / NT)


# ---------------------------------------------------------------------------------- checks
def check(dev):
    import five as M
    from e35_a2_c2_pull import pulls_per_sequence
    torch.set_num_threads(4)
    rng = np.random.default_rng(123)
    out = {}
    for alpha in (0.6, 1.0):
        x = generate(600, 100, alpha, rng)
        xt = torch.as_tensor(x)
        for th in ([0, 0, 0, 0, 0], [1.3, -4.0, -1.5, 3.0, 2.0], [0.07, -0.07, -0.19, 0.19, 0.19]):
            g, L = per_seq_grad(th, x, alpha, dev)
            t5 = torch.tensor(th, dtype=torch.float64, requires_grad=True)
            L5 = M.ce(t5, xt[:, :100], xt[:, 1:], alpha)
            L5.backward()
            out[f'a{alpha} th{th}'] = dict(dL=abs(L.mean() - L5.item()),
                                          dG=float(np.abs(g.mean(0) - t5.grad.numpy()).max()),
                                          G=g.mean(0).tolist())
        # theta=0 vs e35 pulls (a2,b2,c2):  pull = -grad
        g0, _ = per_seq_grad([0] * 5, x, alpha, dev)
        P = pulls_per_sequence(x, alpha)
        out[f'a{alpha} pulls'] = dict(max_per_seq_diff=float(np.abs(-g0[:, 2:] - P).max()),
                                      gating_p_a1_max=float(np.abs(g0[:, :2]).max()))
        # gating at b2=c2=0 but p,a1,a2 nonzero
        gg, _ = per_seq_grad([1.0, -3.0, -2.0, 0, 0], x, alpha, dev)
        out[f'a{alpha} gating(b2=c2=0)'] = float(np.abs(gg[:, :2]).max())
        if alpha == 1.0:
            ga, _ = per_seq_grad([1.3, -4.0, -1.5, 3.0, 2.0], x, alpha, dev)
            out['a1.0 |dL/da1|,|dL/da2| max'] = [float(np.abs(ga[:, 1]).max()), float(np.abs(ga[:, 2]).max())]
    # longer T: compare against a direct dense O(T^2) generalisation of five.forward
    x = generate(40, 400, 0.8, rng)
    th = [0.9, -6.0, -2.0, 5.0, 3.0]
    g, L = per_seq_grad(th, x, 0.8, dev)
    gd, Ld = dense_reference(th, x, 0.8)
    out['T400 dense ref'] = dict(dL=float(np.abs(L - Ld).max()), dG=float(np.abs(g - gd).max()))
    for k, v in out.items():
        print(k, v)
    return out


def dense_reference(theta, x, alpha):
    """five.forward verbatim at any T (dense layer 1), loss over [T/2,T); per-sequence grads by loop"""
    import five as M
    gs, Ls = [], []
    for n in range(x.shape[0]):
        xt = torch.as_tensor(x[n:n + 1])
        T = xt.shape[1] - 1
        t5 = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
        p, a1, a2, b2, c2 = t5
        oh = torch.nn.functional.one_hot(xt[:, :T], 8).double(); noise = (xt[:, :T] >= 4).double()
        i = torch.arange(T).view(-1, 1); j = torch.arange(T).view(1, -1)
        D = (i - j).double().clamp_min(0)
        mask = torch.triu(torch.full((T, T), float('-inf')), diagonal=0).double(); mask[0, 0] = 0
        A1 = torch.softmax(-p * D + a1 * noise.unsqueeze(1) + mask, -1); r = A1 @ oh; rs = r[..., :4]
        s2 = a2 * noise.unsqueeze(1) + b2 * (oh[..., :4] @ rs.transpose(1, 2)) + c2 * (rs @ rs.transpose(1, 2))
        f = torch.softmax(s2 + mask, -1) @ oh
        L = M.token_nll(f[:, T // 2:], xt[:, T // 2 + 1:], M.readout_bias(alpha).double()).mean()
        L.backward(); gs.append(t5.grad.numpy().copy()); Ls.append(L.item())
    return np.array(gs), np.array(Ls)


# ---------------------------------------------------------------------------------- driver
def load_points():
    P = json.load(open(os.path.join(OUT, 'test_points.json')))
    return {pt['id']: (g, pt) for g in ('traj', 'random', 'tsweep') for pt in P[g]}


def update_results(pid, pt, acc, seconds):
    import fcntl
    mean, se, lmean, lse = summarize(acc)
    rec = dict(id=pid, alpha=pt['alpha'], T=pt['T'], theta=pt['theta'], N=int(acc['cnt'].sum()),
               N_per_table=int(acc['cnt'].min()), mean=mean.tolist(), se=se.tolist(),
               z_of_zero=(mean / np.maximum(se, 1e-300)).tolist(), loss=lmean, loss_se=lse,
               seconds=seconds)
    if 'grad_main' in pt:
        rec['grad_main'] = pt['grad_main']
    fn = os.path.join(OUT, 'results.json')
    with open(fn + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        R = json.load(open(fn)) if os.path.exists(fn) else {}
        R[pid] = rec
        json.dump(R, open(fn + '.tmp', 'w'), indent=1)
        os.replace(fn + '.tmp', fn)
    return rec


def run(group, K, dev, ids=None, seed0=0):
    pts = load_points()
    todo = [i for i, (g, _) in pts.items() if g == group and (not ids or i in ids)]
    for pid in todo:
        _, pt = pts[pid]
        fn = os.path.join(OUT, f'pertable_{pid}.npz')
        acc, sec, seeds = None, 0.0, []
        if os.path.exists(fn):
            z = np.load(fn)
            acc = {k: z[k] for k in ('cnt', 'sg', 'sg2', 'sl', 'sl2')}
            sec, seeds = float(z['seconds']), z['seeds'].tolist()
        import zlib
        seed = (zlib.crc32(pid.encode()) % 100000) * 1000 + seed0 + len(seeds)
        t0 = time.time()
        acc = simulate(pt['theta'], pt['alpha'], pt['T'], K, seed, dev, acc)
        sec += time.time() - t0; seeds.append(seed)
        mean, se, lm, lse = summarize(acc)
        np.savez(fn + '.tmp.npz', **acc, seconds=sec, seeds=np.array(seeds), theta=np.array(pt['theta']),
                 alpha=pt['alpha'], T=pt['T'], table_mean=acc['sg'] / acc['cnt'][:, None],
                 tables=TABLES, order=np.array(['p', 'a1', 'a2', 'b2', 'c2']))
        os.replace(fn + '.tmp.npz', fn)
        rec = update_results(pid, pt, acc, sec)
        print(f"{pid:24s} N={rec['N']:7d} t={time.time()-t0:6.1f}s  " +
              ' '.join(f'{m:+.3e}({s:.1e})' for m, s in zip(rec['mean'], rec['se'])), flush=True)


if __name__ == '__main__':
    os.environ.setdefault('TMPDIR', os.path.expanduser('~/.cache/ashu_tmp'))
    torch.set_num_threads(4)
    mode = sys.argv[1]
    if mode == 'check':
        check(sys.argv[2] if len(sys.argv) > 2 else 'cpu')
    elif mode == 'run':
        group, K = sys.argv[2], int(sys.argv[3])
        dev = sys.argv[4] if len(sys.argv) > 4 else 'cuda:2'
        run(group, K, dev, ids=sys.argv[5:])
