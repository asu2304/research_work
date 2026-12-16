"""
E35 a2 -- theory (from the table and alpha only) vs simulated gradients, 5 alpha x 5 T grid.
theory:  P_inf (T -> inf, closed form), exact DP (T <= 3162, from runs/e35_theory/a2/exact_grid.json),
         asym1 = P_inf + kappa * mean_W(1/i)  (used at T = 17783, 1e5; remainder O(T^-2) ~ 1e-8 there).
sim:     runs/e35_pulls_sim (N = 10^4 sequences per cell, column P_a).
"""
import os, sys, json, glob, math
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e35_a2_exact import orbits, Pmat, p_inf, kappa, window, TABLES, exact_Pa
R = os.path.join(HERE, '..', 'runs')
AL = [0.2, 0.4, 0.6, 0.8]; TT = [100, 562, 3162, 17783, 100000]

def drawn(a, T):
    """table indices of every simulated sequence in the cell (from e35_replay_tables.py)"""
    fs = sorted(glob.glob(os.path.join(R, 'e35_pulls_sim', f'tables_a{a}_T{T}_s*.npy')))
    return np.concatenate([np.load(f) for f in fs])

def sim():
    G = {}
    for f in glob.glob(os.path.join(R, 'e35_pulls_sim', 'sim_*.json')):
        r = json.load(open(f)); G.setdefault((r['alpha'], r['T']), []).append(r)
    out = {}
    for k, rs in G.items():
        N = np.array([r['N'] for r in rs]); m = np.array([r['mean'] for r in rs]); se = np.array([r['se'] for r in rs])
        out[k] = ((N[:, None] * m).sum(0) / N.sum(), np.sqrt(((N[:, None] * se) ** 2).sum(0)) / N.sum(), int(N.sum()))
    return out

if __name__ == '__main__':
    S = sim()
    ex = {(r['alpha'], r['T']): r['exact'] for r in json.load(open(os.path.join(R, 'e35_theory', 'a2', 'exact_grid.json')))}
    reps, sizes, groups = orbits(); Ps = [Pmat(TABLES[r]) for r in reps]
    orb = np.zeros(len(TABLES), int)
    for o, g_ in enumerate(groups): orb[g_] = o
    cache = os.path.join(R, 'e35_theory', 'a2', 'per_orbit_exact.json')
    PO = json.load(open(cache)) if os.path.exists(cache) else {}
    rows = []
    for a in AL:
        pi_o = np.array([p_inf(P, a)[0] for P in Ps]); ka_o = np.array([kappa(P, a) for P in Ps])
        pinf = float((pi_o * sizes).sum() / sizes.sum())
        kap = float((ka_o * sizes).sum() / sizes.sum())
        for T in TT:
            hw = float(np.mean(1.0 / window(T)))
            asym = pinf + kap * hw
            if T <= 3162:
                key = f'{a}_{T}'
                if key not in PO:
                    PO[key] = exact_Pa(a, T, (reps, sizes, groups))[1].tolist()
                    json.dump(PO, open(cache, 'w'))
                per = np.array(PO[key]); kind = 'exact DP'
            else:
                per = pi_o + ka_o * hw; kind = 'P_inf+kappa/i'
            th = float((per * sizes).sum() / sizes.sum())
            th_mix = float(per[orb[drawn(a, T)]].mean())
            m, se, N = S[(a, T)]
            rows.append(dict(alpha=a, T=T, N=N, sim=float(m[0]), se=float(se[0]), pinf=pinf, kappa=kap,
                             asym1=asym, theory=th, theory_drawn=th_mix, theory_kind=kind,
                             z=float((m[0] - th) / se[0]), z_drawn=float((m[0] - th_mix) / se[0])))
    json.dump(rows, open(os.path.join(R, 'e35_theory', 'a2', 'summary_grid.json'), 'w'), indent=1)
    for r in rows:
        print(f"{r['alpha']:.1f} {r['T']:>6} sim {r['sim']:+.6f}({r['se']:.1e}) theory {r['theory']:+.6f} [{r['theory_kind']}] z {r['z']:+.2f} | drawn-tables theory {r['theory_drawn']:+.6f} z {r['z_drawn']:+.2f}  Pinf {r['pinf']:+.6f}")
    print('chi2 all-tables', sum(r['z'] ** 2 for r in rows), 'chi2 drawn-tables', sum(r['z_drawn'] ** 2 for r in rows), 'dof', len(rows))

    cols = plt.cm.viridis(np.linspace(0, 0.9, len(AL)))
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for c, a in zip(cols, AL):
        R_ = [r for r in rows if r['alpha'] == a]; T = np.array([r['T'] for r in R_])
        Tf = np.logspace(2, 5, 200)
        ax[0].plot(Tf, [R_[0]['pinf'] + R_[0]['kappa'] * 2 * math.log(2) / t for t in Tf], color=c, lw=1.5)
        ax[0].axhline(R_[0]['pinf'], color=c, ls=':', lw=1)
        ax[0].errorbar(T, [r['sim'] for r in R_], [2 * r['se'] for r in R_], fmt='o', color=c, ms=6, label=rf'simulated, $\alpha$={a}')
        ax[1].errorbar(T, [r['z_drawn'] for r in R_], 1, fmt='o-', color=c, ms=6, capsize=2, label=rf'$\alpha$={a}')
        pass
    ax[0].set(xscale='log', xlabel='context length $T$', ylabel=r'$P_a=-\partial L/\partial a_2$',
              title=r'simulated (dots) vs theory (lines; dotted = $T\to\infty$)')
    ax[0].legend(fontsize=8)
    ax[1].axhspan(-2, 2, color='0.9'); ax[1].axhline(0, color='k', lw=0.8)
    ax[1].set(xscale='log', xlabel='context length $T$', ylabel='(simulated $-$ theory) / s.e.', ylim=(-4, 4),
              title=r'difference in standard errors (grey: $\pm2$)')
    ax[1].legend(fontsize=8, ncol=2)
    # panel 3: EVERY table at T = 100 (exact DP), scaled by alpha^2 (1-alpha)
    from e35_a2_bound import Gamma, Gn
    d = np.load(os.path.join(R, 'e35_theory', 'a2', 'cert_T100.npz'))
    al, Rr, sz = d['alpha'], d['R'], d['sizes']; k = al >= 0.01
    ax[2].fill_between(al[k], Rr[k].min(1), Rr[k].max(1), color='tab:blue', alpha=0.25, label='exact, all 1296 tables (range)')
    ax[2].plot(al[k], (Rr[k] * sz).sum(1) / sz.sum(), color='tab:blue', lw=2, label='exact, table average')
    ag = np.linspace(0.01, 0.999, 300); bsig = 0.01
    ax[2].plot(ag, -1 / ((ag + 1 + 4 * bsig) * (ag + 4 * bsig)), 'k--', lw=1.5, label=r'$T\to\infty$: upper bound, every table')
    ab = np.linspace(0.12, 0.999, 200)
    ax[2].plot(ab, [(Gn(a) - Gamma(100, a)) / a for a in ab], color='tab:red', lw=1.5, label=r'hand bound at $T=100$, every table')
    ax[2].axhline(0, color='k', lw=0.8)
    ax[2].set(xscale='log', xlabel=r'$\alpha$', ylabel=r'$P_a\,/\,\alpha^2(1-\alpha)$', ylim=(-30, 2),
              title=r'every table is negative ($T=100$)')
    ax[2].legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    out = os.path.join(HERE, '..', 'meetings', '2026-12-16_wednesday_meet', 'a2_theory_vs_simulation.png')
    fig.savefig(out, dpi=200); print(out)
