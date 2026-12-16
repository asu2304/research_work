"""
E35 c2 -- theory (from the table and alpha only) vs simulated gradients, 5 alpha x 5 T grid.

theory per table orbit (66 orbits), each computed from (P, alpha) with no sampling:
  T = 100            exact DP              (runs/e35_theory/c2_exact/dp_a*_T400.npz, e35_c2_exact_dp.py)
  T = 562..17783     moment DP             (mom_T20000_e20.npz; w expanded to 4th order; = exact to 5e-4 at T=1000)
  T = 100000         per-orbit fit of i*e(i) = a ln i + c + (d ln i + e)/i on i >= 2000 of the moment DP
  closed form        T P_c = Gam * T avg(H_{i-1}/i) + beta * T avg(1/i)   (e35_c2_expand_theory.constants)
sim:  runs/e35_pulls_sim (column P_c); "drawn" = theory averaged over the tables the simulation actually drew.
"""
import os, sys, json, glob, math
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES, recurrent_classes
from e35_c2_expand_theory import constants, avg_weights, two_class, batch_objects, mechanisms
from e35_c2_exact_moments import total
R = os.path.join(HERE, '..', 'runs'); CX = os.path.join(R, 'e35_theory', 'c2_exact')
AL = [0.2, 0.4, 0.6, 0.8, 1.0]; TT = [100, 562, 3162, 17783, 100000]


def window_mean(i, e, T):
    """mean over integer i in [T/2, T) of e(i), from samples e at increasing i (interpolate i*e(i) in log i)"""
    q = np.arange(T // 2, T)
    return float(np.mean(np.interp(np.log(q), np.log(i), i * e) / q))


def sim_cells():
    G = {}
    for f in glob.glob(os.path.join(R, 'e35_pulls_sim', 'sim_*.json')):
        r = json.load(open(f)); G.setdefault((r['alpha'], r['T']), []).append(r)
    out = {}
    for k, rs in G.items():
        N = np.array([r['N'] for r in rs]); m = np.array([r['mean'] for r in rs]); se = np.array([r['se'] for r in rs])
        out[k] = (float((N * m[:, 2]).sum() / N.sum()), float(np.sqrt(((N * se[:, 2]) ** 2).sum()) / N.sum()), int(N.sum()))
    return out


def drawn(a, T):
    fs = sorted(glob.glob(os.path.join(R, 'e35_pulls_sim', f'tables_a{a}_T{T}_s*.npy')))
    return np.concatenate([np.load(f) for f in fs])


if __name__ == '__main__':
    S = sim_cells()
    mom = np.load(os.path.join(CX, 'mom_T20000_e20.npz'))
    reps, counts = mom['reps'], mom['counts']
    w = counts / counts.sum()
    ids = np.load(os.path.join(CX, 'dp_a0.6_T400.npz'))['ids']           # table index -> orbit index
    # sanity: orbit representative of every table has the same orbit id as the table itself
    e_mom_all = total({k: mom[k] for k in mom.files if k not in ('reps', 'counts', 'alphas', 'i', 'gPA', 'gstart', 'gPB', 'mass')}).sum(2)  # (5,66,ni)
    im = mom['i']
    rows, curves = [], {}
    for ai, a in enumerate(AL):
        dp = np.load(os.path.join(CX, f'dp_a{a}_T400.npz'))
        e_dp = dp['total'].sum(1)                                           # (66, 400), e(i) at i = 0..399
        e_m = e_mom_all[ai]                                                 # (66, ni)
        # closed form per orbit
        cst = []
        for k in range(len(reps)):
            succ = [list(x) for x in reps[k]]
            if two_class(succ):
                cst.append((0.0, 0.0))
            else:
                c = constants(succ, a); cst.append((float(c['Gam']), float(c['beta'])))
        cst = np.array(cst)
        # per-orbit fit for T = 1e5
        sel = im >= 2000; L = np.log(im[sel])
        X = np.vstack([L, np.ones_like(L), L / im[sel], 1 / im[sel]]).T
        coef = np.linalg.lstsq(X, (im[sel] * e_m[:, sel]).T, rcond=None)[0]   # (4, 66)
        for T in TT:
            if T <= 400:
                per = e_dp[:, T // 2:T].mean(1); kind = 'exact DP'
            elif T <= 20000:
                per = np.array([window_mean(im, e_m[k], T) for k in range(len(reps))]); kind = 'moment DP'
            else:
                q = np.arange(T // 2, T); Lq = np.log(q)
                Xq = np.vstack([Lq, np.ones_like(Lq), Lq / q, 1 / q]).T
                per = (Xq @ coef).mean(0) / 1.0
                per = np.array([np.mean((Xq @ coef[:, k]) / q) for k in range(len(reps))]); kind = 'fit of moment DP'
            Ha, Ia = avg_weights(T)
            per_cf = cst[:, 0] * Ha + cst[:, 1] * Ia
            th = float((w * per).sum()); cf = float((w * per_cf).sum())
            idx = ids[drawn(a, T)]
            th_d = float(per[idx].mean())
            m, se, N = S[(a, T)]
            rows.append(dict(alpha=a, T=T, N=N, sim=m, se=se, theory=th, theory_kind=kind, theory_drawn=th_d,
                             closed_form=cf, z=(m - th) / se, z_drawn=(m - th_d) / se,
                             n_neg_tables=int((per < 0).dot(counts))))
        Tf = np.unique(np.logspace(2, 5, 60).astype(int))
        curves[a] = (Tf, [float((w * (cst[:, 0] * avg_weights(T)[0] + cst[:, 1] * avg_weights(T)[1])).sum()) * T for T in Tf],
                     float((w * cst[:, 1]).sum()), float((w * cst[:, 0]).sum()))
    json.dump(rows, open(os.path.join(R, 'e35_theory', 'c2_summary_grid.json'), 'w'), indent=1)
    for r in rows:
        print(f"{r['alpha']:.1f} {r['T']:>6} sim {r['sim']:+.4e}({r['se']:.1e}) theory {r['theory']:+.4e} [{r['theory_kind']}] "
              f"z {r['z']:+.2f} | drawn {r['theory_drawn']:+.4e} z {r['z_drawn']:+.2f} | closed form {r['closed_form']:+.4e} "
              f"| T*sim {r['T']*r['sim']:.4f} | neg tables {r['n_neg_tables']}")
    print('chi2 all', sum(r['z'] ** 2 for r in rows), 'chi2 drawn', sum(r['z_drawn'] ** 2 for r in rows), 'dof', len(rows))

    # mechanisms (table average) on an alpha grid
    ag = np.linspace(0.05, 1.0, 39); mech = {'M1': [], 'M2': [], 'M3': [], 'tot': []}
    one = [list(map(list, t)) for t in TABLES if len(recurrent_classes([list(x) for x in t])) == 1]
    for a in ag:
        o = batch_objects(one, a); mm = mechanisms(o)
        f = len(one) / len(TABLES)
        mech['M1'].append(f * float(np.mean(mm['M1_transient']['beta']))); mech['M2'].append(f * float(np.mean(mm['M2_displacement']['beta'])))
        mech['M3'].append(f * float(np.mean(mm['M3_bias']['beta']))); mech['tot'].append(f * float(np.mean(mm['total']['beta'])))
    json.dump(dict(alpha=ag.tolist(), **mech), open(os.path.join(R, 'e35_theory', 'c2_mechanisms.json'), 'w'), indent=1)

    cols = plt.cm.viridis(np.linspace(0, 0.9, len(AL)))
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for c, a in zip(cols, AL):
        R_ = [r for r in rows if r['alpha'] == a]; T = np.array([r['T'] for r in R_])
        Tf, cf, _, _ = curves[a]
        ax[0].plot(Tf, cf, color=c, lw=1.5)
        ax[0].plot(T, [r['T'] * r['theory'] for r in R_], 'x--', color=c, ms=9, mew=2, lw=0.8)
        ax[0].errorbar(T, [r['T'] * r['sim'] for r in R_], [2 * r['T'] * r['se'] for r in R_], fmt='o', color=c, ms=6,
                       mfc='none', mew=1.5, label=rf'$\alpha$={a}')
        ax[1].errorbar(T * (1 + 0.04 * (a - 0.6)), [r['z_drawn'] for r in R_], 1, fmt='o-', color=c, ms=6, capsize=2, label=rf'$\alpha$={a}')
    ax[0].set(xscale='log', xlabel='context length $T$', ylabel=r'$T\times P_c$,  $P_c=-\partial L/\partial c_2$',
              title=r'simulated (o) vs exact theory (x); solid = closed form $T\to\infty$')
    ax[0].legend(fontsize=8, ncol=2)
    ax[1].axhspan(-2, 2, color='0.9'); ax[1].axhline(0, color='k', lw=0.8)
    ax[1].set(xscale='log', xlabel='context length $T$', ylabel='(simulated $-$ theory) / s.e.', ylim=(-4, 4),
              title=r'difference in standard errors (grey: $\pm2$)')
    ax[1].legend(fontsize=8, ncol=3)
    ax[2].fill_between(ag, 0, mech['M1'], color='tab:green', alpha=0.35, label='M1 forgotten (transient) tokens  $>0$')
    ax[2].fill_between(ag, 0, mech['M2'], color='tab:red', alpha=0.35, label='M2 noise / key-0 brake  $\\leq0$')
    ax[2].plot(ag, mech['M3'], color='tab:orange', lw=1.5, label='M3 bias $b_{\\rm sig}$ remainder')
    ax[2].plot(ag, mech['tot'], color='k', lw=2.2, label=r'total $\beta$ (table average)')
    ax[2].axhline(0, color='k', lw=0.8)
    ax[2].set(xlabel=r'$\alpha$', ylabel=r'$\beta$  ($T P_c\to2\ln2\,\beta$)', title='where the pull comes from')
    ax[2].legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    out = os.path.join(HERE, '..', 'meetings', '2026-12-16_wednesday_meet', 'c2_theory_vs_simulation.png')
    fig.savefig(out, dpi=200); print(out)
