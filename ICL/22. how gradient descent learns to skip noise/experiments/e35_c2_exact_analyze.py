"""
E35 c2_exact -- analysis of the exact DP (e35_c2_exact_dp.py) and the k-moment DP (e35_c2_exact_moments.py).

  python e35_c2_exact_analyze.py exact      # certificate tables: P_c(T) exact, T <= 1000, averaged + per table
  python e35_c2_exact_analyze.py decomp     # mechanism decomposition at T = 100 and T = 1000 (exact)
  python e35_c2_exact_analyze.py asym       # large-T form from the moment DP, vs the lnT/T prediction alpha^2 K
Writes JSON next to the npz files in runs/e35_theory/c2_exact/.
"""
import os, sys, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES, recurrent_classes, B_SIG
from e35_c2_exact_dp import shapes, Pmat, OUT

ALPHAS = [0.2, 0.4, 0.6, 0.8, 1.0]
SIM = {  # brief, simulation mean (s.e.)
    (0.2, 100): (8.8384e-06, 2.1e-06), (0.2, 1000): (2.5135e-06, 5.0e-07), (0.2, 10000): (2.6821e-07, 1.8e-07),
    (0.6, 100): (3.2229e-04, 1.1e-05), (0.6, 1000): (5.0002e-05, 3.6e-06), (0.6, 10000): (1.9987e-06, 7.6e-07),
    (1.0, 100): (1.3088e-03, 2.9e-05), (1.0, 1000): (1.8933e-04, 1.1e-05), (1.0, 10000): (1.5945e-05, 4.6e-06)}


def table_theory(tab, alpha):
    """lnT/T coefficient K = sum_y g_y sum_s pi_s^2 D(s,y), g_y = alpha pi_y/(alpha pi_y + b_sig),
    absorption-weighted over recurrent classes; plus descriptors."""
    P4 = Pmat(tab); Pn = np.linalg.matrix_power(P4, 64)
    K = 0.0; desc = []
    for c in recurrent_classes(tab):
        absorb = 0.25 * Pn[:, list(c)].sum(); k = len(c); P = P4[np.ix_(c, c)]
        A = np.vstack([P.T - np.eye(k), np.ones((1, k))])
        pi = np.linalg.lstsq(A, np.r_[np.zeros(k), 1.0], rcond=None)[0]
        Z = np.linalg.inv(np.eye(k) - P + np.outer(np.ones(k), pi)); D = Z - np.eye(k)
        Cp = (pi[:, None] ** 2 * D).sum(0)
        g = alpha * pi / (alpha * pi + B_SIG)
        K += absorb * (g * Cp).sum()
        desc.append(dict(cls=list(c), absorb=round(absorb, 4), pi=np.round(pi, 4).tolist(),
                         uniform=bool(np.allclose(pi, 1 / k))))
    return K, desc


def structure(tab):
    """(number of transient signal states, number of recurrent classes)"""
    cl = recurrent_classes(tab)
    return 4 - len(set(x for c in cl for x in c)), len(cl)


GROUPS = {'irreducible': (0, 1), 'two_classes': (0, 2), 'one_transient': (1, 1), 'two_transient': (2, 1)}


def group_masks(reps):
    st = [structure(t) for t in reps]
    return {g: np.array([x == v for x in st]) for g, v in GROUPS.items()}


def burnin_theory(tab, alpha):
    """lead for tables with transient states: i*e(i) -> alpha^3 E[tau] (sum_y g_y pi_y)(sum_s pi_s^2),
    tau = number of positions before the first recurrent token = (E[N_pre]+1)/alpha - 1,
    N_pre = number of transient signal tokens (first signal token uniform on S)."""
    P4 = Pmat(tab); cl = recurrent_classes(tab)
    if len(cl) != 1:
        return 0.0, 0.0
    c = list(cl[0]); tr = [s for s in range(4) if s not in c]
    k = len(c); P = P4[np.ix_(c, c)]
    A = np.vstack([P.T - np.eye(k), np.ones((1, k))])
    pi = np.linalg.lstsq(A, np.r_[np.zeros(k), 1.0], rcond=None)[0]
    if tr:
        Q = P4[np.ix_(tr, tr)]
        Npre = 0.25 * np.linalg.inv(np.eye(len(tr)) - Q).sum()
    else:
        Npre = 0.0
    tau = (Npre + 1) / alpha - 1
    g = alpha * pi / (alpha * pi + B_SIG)
    return alpha ** 3 * tau * (g * pi).sum() * (pi ** 2).sum(), tau


def window(e, T):
    return e[..., T // 2:T].mean(-1)


def load_exact(alpha):
    for T in (1000, 400):
        f = os.path.join(OUT, f'dp_a{alpha}_T{T}.npz')
        if os.path.exists(f):
            return np.load(f)
    raise FileNotFoundError(alpha)


def mode_exact():
    reps, counts, ids = shapes()
    W = counts / counts.sum()
    out = {}
    for a in ALPHAS:
        d = load_exact(a)
        e = d['total'].sum(1)                      # (66, Tmax) per-query expected vote, all targets
        row = {}
        for T in (20, 50, 100, 200, 400, 1000):
            if T > e.shape[-1]:
                continue
            pt = window(e, T)
            row[T] = dict(avg=float(W @ pt), min=float(pt.min()), n_neg_shapes=int((pt < 0).sum()),
                          n_neg_tables=int(counts[pt < 0].sum()))
            if (a, T) in SIM:
                m, se = SIM[(a, T)]; row[T]['sim'] = m; row[T]['z'] = (m - row[T]['avg']) / se
        gm = group_masks(reps)
        for T in row:
            pt = window(e, T)
            row[T]['groups'] = {g: dict(n_tables=int(counts[mk].sum()), contrib=float(W[mk] @ pt[mk]),
                                        n_neg=int(counts[mk][pt[mk] < 0].sum()), min=float(pt[mk].min()),
                                        max=float(pt[mk].max())) for g, mk in gm.items()}
        pt = window(e, 100)
        neg = []
        for s in np.where(pt < 0)[0]:
            K, desc = table_theory(reps[s], a)
            neg.append(dict(shape=int(s), table=reps[s].tolist(), n_tables=int(counts[s]), Pc100=float(pt[s]),
                            PcTmax=float(window(e, e.shape[-1])[s]), K=K, classes=desc))
        out[a] = dict(T=row, negative_at_100=neg)
        print(f'alpha {a}: ' + '  '.join(f'T={T}: {v["avg"]:+.4e}' + (f' (sim z={v["z"]:+.2f})' if 'z' in v else '')
                                         + f' neg {v["n_neg_tables"]}/1296' for T, v in row.items()), flush=True)
        for T in row:
            print(f'   T={T} groups: ' + '  '.join(f'{g}: {v["contrib"]:+.3e} (neg {v["n_neg"]}/{v["n_tables"]})'
                                                  for g, v in row[T]['groups'].items()))
        for nn in neg[:0]:
            print('    neg shape', nn['shape'], nn['table'], f'x{nn["n_tables"]}', f'Pc100={nn["Pc100"]:+.3e}',
                  f'PcTmax={nn["PcTmax"]:+.3e}', f'K={nn["K"]:+.2e}', [(c['cls'], c['uniform']) for c in nn['classes']])
    json.dump(out, open(os.path.join(OUT, 'exact_summary.json'), 'w'), indent=1, default=float)
    # per-table P_c at T=100 for every shape and alpha
    per = {a: window(load_exact(a)['total'].sum(1), 100).tolist() for a in ALPHAS}
    json.dump(dict(shapes=reps.tolist(), counts=counts.tolist(), Pc100=per), open(os.path.join(OUT, 'per_shape_T100.json'), 'w'))


PIECES = ['A_hit', 'A_PB', 'L', 'Hf', 'Wf']


def mode_decomp():
    """exact decomposition (A, L, Hf polynomial -> exact from the moment DP; Wf = exact total - the rest)"""
    reps, counts, ids = shapes(); W = counts / counts.sum()
    mom = np.load(os.path.join(OUT, 'mom_T400_e1.npz'))
    TM = len(mom['i']) + 1
    assert (mom['i'] == np.arange(1, TM)).all()
    out = {}
    for ia, a in enumerate(ALPHAS):
        ex = load_exact(a)['total'][:, :, 1:TM]                  # (66,5,TM-1), i = 1..TM-1
        pc = {k: mom[k][ia] for k in ['A_hit', 'A_PB', 'L', 'Hf', 'Wf1', 'Wf2', 'Wf3', 'gPA', 'gstart', 'gPB']}
        pc['Wf'] = ex - pc['A_hit'] - pc['A_PB'] - pc['L'] - pc['Hf']
        pc['total'] = ex
        res = {}
        gm = group_masks(reps)
        for T in (100, 400):
            def win(x, ysel, mk=None):                         # table-avg window mean (contribution), i shift 1
                v = x[:, ysel, T // 2 - 1:T - 1].sum(1).mean(-1)
                return float(W @ v) if mk is None else float(W[mk] @ v[mk])
            res[T] = {k: dict(all=win(v, slice(0, 5)), sig=win(v, slice(0, 4)), noise=win(v, slice(4, 5)),
                              **{g: win(v, slice(0, 5), mk) for g, mk in gm.items()})
                      for k, v in pc.items()}
        out[a] = res
        for T in (100, 400):
            r = res[T]
            print(f'alpha {a} T {T}: total {r["total"]["all"]:+.3e} = ' + ' + '.join(
                f'{k} {r[k]["all"]:+.3e}' for k in PIECES) + f'   [Wf1 {r["Wf1"]["all"]:+.2e}]'
                f'   sig {r["total"]["sig"]:+.3e} noise {r["total"]["noise"]:+.3e}'
                f'   | E[X] split (global): PA {r["gPA"]["all"]:+.2e} start {r["gstart"]["all"]:+.2e} PB {r["gPB"]["all"]:+.2e}',
                flush=True)
            for g in GROUPS:
                print(f'      {g:14s} total {r["total"][g]:+.3e} = ' + ' + '.join(f'{k} {r[k][g]:+.3e}' for k in PIECES)
                      + f'  | PA {r["gPA"][g]:+.2e} start {r["gstart"][g]:+.2e} PB {r["gPB"][g]:+.2e}', flush=True)
    json.dump(out, open(os.path.join(OUT, 'decomp_summary.json'), 'w'), indent=1)


def mode_asym():
    reps, counts, ids = shapes(); W = counts / counts.sum()
    d = np.load(os.path.join(OUT, os.environ.get('MOM', 'mom_T20000_e20.npz')))
    i = d['i'].astype(float)
    out = {}
    for ia, a in enumerate(ALPHAS):
        tot = sum(d[k][ia] for k in ['A_hit', 'A_PB', 'L', 'Hf', 'Wf1', 'Wf2', 'Wf3', 'Wf4'])   # (66,5,n)
        e = tot.sum(1)                                        # (66,n)
        g = W @ e * i                                         # i * e(i), table average
        Ks = np.array([table_theory(t, a)[0] for t in reps]); EK = float(W @ Ks)
        sel = i >= 2000
        X = np.stack([np.log(i[sel]), np.ones(sel.sum()), np.log(i[sel]) / i[sel], 1 / i[sel]], 1)
        coef = np.linalg.lstsq(X, g[sel], rcond=None)[0]
        # per-table slope in ln i
        Gt = e * i
        Xt = X
        ct = np.linalg.lstsq(Xt, Gt[:, sel].T, rcond=None)[0]   # (4,66)
        gm = group_masks(reps)
        bt = np.array([burnin_theory(t, a)[0] for t in reps])
        groups = {}
        for gname, mk in gm.items():
            gi = W[mk] @ e[mk] * i
            groups[gname] = dict(i_e={int(i[j]): float(gi[j]) for j in (50, 100, 250, 500, len(i) - 1)},
                                 burnin_pred=float(W[mk] @ bt[mk]), lnT_coef=float(a * a * (W[mk] @ Ks[mk])))
        out_tab = [dict(shape=int(sh), table=reps[sh].tolist(), i_e_last=float(e[sh, -1] * i[-1]),
                        i_e_mid=float(e[sh, 500] * i[500]), burnin=float(bt[sh]), a2K=float(a * a * Ks[sh]))
                   for sh in range(len(reps))]
        pieces = {k: float(W @ d[k][ia].sum(1)[:, -1] * i[-1]) for k in ['A_hit', 'A_PB', 'L', 'Hf', 'Wf1', 'Wf2', 'Wf3']}
        Pc = {}
        for T in (1000, 2000, 5000, 10000, 20000):
            ii = np.arange(T // 2, T)                         # interpolate i*e(i) (smooth) to every query
            Pc[T] = float(np.mean(np.interp(ii, i, g) / ii))
        out[a] = dict(fit=dict(a_lni=coef[0], c=coef[1], lni_over_i=coef[2], over_i=coef[3]), alpha2_EK=a * a * EK,
                      i_e_at=dict(zip([int(x) for x in i[[50, 100, 250, 500, -1]]], g[[50, 100, 250, 500, -1]].tolist())),
                      Pc=Pc, TPc={T: T * v for T, v in Pc.items()}, pieces_i_e_last=pieces,
                      per_table_slope=dict(max_abs_diff=float(np.abs(ct[0] - a * a * Ks).max()),
                                           corr=float(np.corrcoef(ct[0], a * a * Ks)[0, 1])),
                      groups=groups, per_table=out_tab,
                      Wf3_over_total_last=float(abs(W @ d['Wf3'][ia].sum(1)[:, -1]) / abs(W @ e[:, -1])))
        print(a, json.dumps({k: v for k, v in out[a].items() if k != 'per_table'}, default=float), flush=True)
    json.dump(out, open(os.path.join(OUT, 'asym_summary.json'), 'w'), indent=1, default=float)


def mode_pertable():
    """per-shape asymptotic constants: i*e(i) = alpha^2 K ln i + c + (d ln i + e)/i, slope FIXED to theory, i >= 2000"""
    reps, counts, ids = shapes()
    d = np.load(os.path.join(OUT, 'mom_T20000_e20.npz')); i = d['i'].astype(float)
    grid = json.load(open(os.path.join(OUT, 'grid_T100.json')))
    sel = i >= 2000
    out = {}
    for ia, a in enumerate(ALPHAS):
        e = sum(d[k][ia] for k in ['A_hit', 'A_PB', 'L', 'Hf', 'Wf1', 'Wf2', 'Wf3']).sum(1)
        pt100 = np.array(grid['res'][str(a)]['per_shape'])
        rows = []
        for sh in range(len(reps)):
            K, desc = table_theory(reps[sh], a)
            y = e[sh, sel] * i[sel] - a * a * K * np.log(i[sel])
            X = np.stack([np.ones(sel.sum()), np.log(i[sel]) / i[sel], 1 / i[sel]], 1)
            c = np.linalg.lstsq(X, y, rcond=None)[0]
            asym_sign = np.sign(K) if abs(K) > 1e-12 else np.sign(c[0]) if abs(c[0]) > 1e-9 else 0.0
            rows.append(dict(shape=sh, table=reps[sh].tolist(), n_tables=int(counts[sh]), structure=structure(reps[sh]),
                             K=K, a2K=a * a * K, c=float(c[0]), Pc100=float(pt100[sh]), TPc20000=None,
                             sign100=int(np.sign(pt100[sh])) if abs(pt100[sh]) > 1e-15 else 0, sign_inf=int(asym_sign)))
        out[a] = rows
        n_neg_inf = sum(r['n_tables'] for r in rows if r['sign_inf'] < 0)
        n_neg_100 = sum(r['n_tables'] for r in rows if r['sign100'] < 0)
        n_zero = sum(r['n_tables'] for r in rows if r['sign_inf'] == 0)
        print(f'alpha {a}: negative at T=100: {n_neg_100}/1296; negative as T->inf: {n_neg_inf}/1296 (exactly zero: {n_zero})', flush=True)
    json.dump(out, open(os.path.join(OUT, 'per_table_asym.json'), 'w'), indent=0, default=float)


if __name__ == '__main__':
    globals()['mode_' + sys.argv[1]]()
