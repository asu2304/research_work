"""E36 figures: the five-gradient field, theory (no sampling) vs simulated expected gradients.
Reads runs/e36_field/{sim,limA,limB,finT,small}; writes PNGs into the meeting folder + a summary json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
R = os.path.join(F22, 'runs', 'e36_field')
OUT = os.path.join(F22, 'meetings', '2026-12-16_wednesday_meet')
NAMES = ['p', 'a_1', 'a_2', 'b_2', 'c_2']
COL = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c', '#9467bd']


def load(p):
    p = os.path.join(R, p)
    return json.load(open(p)) if os.path.exists(p) else {}


sim, limA, limB = load('sim/results.json'), load('limA/ginf_points.json'), load('limB/ginf_points.json')
finT, small = load('finT/gT_points.json'), load('small/gsmall_points.json')
ginf = {k: np.array(v['G']) for k, v in limA.items()}
gfin = {k: np.array(v.get('best_G_T', v.get('G_T'))) for k, v in finT.items() if v.get('best_version') == 'v2'}
gsm = {k: np.array(v['G_best']) for k, v in small.items()}
S = {k: (np.array(v['mean']), np.array(v['se'])) for k, v in sim.items()}
summary = {}

# ------------------------------------------------------------------ fig 1: T sweep -> G_inf
ths = sorted({k.rsplit('_T', 1)[0] for k in sim if k.startswith('tsweep')})
Ts = [100, 200, 400, 800, 1600]
fig, ax = plt.subplots(1, 5, figsize=(17, 3.9))
mk = ['o', 's', '^', 'v', 'D', 'P']
for c in range(5):
    for n, th in enumerate(ths):
        gi = ginf.get(f'{th}_T100')
        if gi is None or abs(gi[c]) < 1e-12:
            continue
        m = np.array([S[f'{th}_T{T}'][0][c] for T in Ts]) / gi[c]
        e = np.array([S[f'{th}_T{T}'][1][c] for T in Ts]) / abs(gi[c])
        ax[c].errorbar(1 / np.array(Ts), m, e, fmt=mk[n] + '-', ms=4, lw=1, capsize=2,
                       label=th.replace('tsweep_', '').replace('_', ' step '))
    ax[c].axhline(1, color='k', lw=1.2, ls='--')
    ax[c].plot([0], [1], '*', color='k', ms=14, zorder=5)
    ax[c].axhline(0, color='grey', lw=0.5)
    ax[c].set_xlim(-0.0004, 0.0105)
    if c == 4:
        ax[c].set_ylim(-0.5, 4)
    ax[c].set_title(f'$\\partial L/\\partial {NAMES[c]}$', fontsize=14)
    ax[c].set_xlabel('1/T')
ax[0].set_ylabel('simulated $G_T$ / theory $G_\\infty$')
ax[4].legend(fontsize=7, loc='lower right')
fig.suptitle('As T grows, the simulated gradient converges to the theory value (star = theory at T = ∞)', fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'five_fig1_tsweep.png'), dpi=150)
plt.close(fig)

# Richardson extrapolation 2 G_1600 - G_800 vs theory
rich = {}
for th in ths:
    g16, s16 = S[f'{th}_T1600']; g8, s8 = S[f'{th}_T800']
    ex, se = 2 * g16 - g8, np.sqrt(4 * s16 ** 2 + s8 ** 2)
    gi = ginf[f'{th}_T100']
    rich[th] = dict(extrap=ex.tolist(), se=se.tolist(), theory=gi.tolist(), z=((ex - gi) / se).tolist(),
                    rel=(np.abs(ex - gi) / np.maximum(np.abs(gi), 1e-12)).tolist())
summary['tsweep_richardson'] = rich

# ------------------------------------------------------------------ fig 2: trajectory, T = 100
alphas = ['0.2', '0.4', '0.6', '0.8', '1.0']
steps = [0, 1, 2, 5, 10, 20, 50, 100, 300, 1000]
fig, ax = plt.subplots(5, 5, figsize=(17, 15.5))
traj_rows = []
for r, a in enumerate(alphas):
    for c in range(5):
        A = ax[r, c]
        x = np.array(steps) + 1
        m = np.array([S[f'traj_a{a}_s{s}'][0][c] for s in steps])
        e = np.array([S[f'traj_a{a}_s{s}'][1][c] for s in steps])
        A.errorbar(x, m, 2 * e, fmt='o', color='k', ms=4, capsize=2, label='simulation (±2 s.e.)', zorder=4)
        gi = [ginf.get(f'traj_a{a}_s{s}', np.full(5, np.nan))[c] for s in steps]
        A.plot(x, gi, '--', color='grey', lw=1.3, label='theory $T\\to\\infty$')
        if a == '1.0' and c in (1, 2):
            A.cla(); A.text(0.5, 0.5, 'exactly 0\n(no noise)', ha='center', va='center', fontsize=13,
                            transform=A.transAxes); A.set_xticks([]); A.set_yticks([])
            if r == 0: A.set_title(f'$\\partial L/\\partial {NAMES[c]}$', fontsize=14)
            continue
        xs = [s + 1 for s in steps if f'traj_a{a}_s{s}' in gsm and s <= 2]
        if xs:
            A.plot(xs, [gsm[f'traj_a{a}_s{s - 1}'][c] for s in xs], '-', color=COL[0], lw=2,
                   label='theory early (steps 0-2, exact in p)')
        xf = [s + 1 for s in steps if f'traj_a{a}_s{s}' in gfin]
        if xf:
            A.plot(xf, [gfin[f'traj_a{a}_s{s - 1}'][c] for s in xf], 'x-', color=COL[2], lw=1.5, ms=7,
                   label='theory T=100 (limit + 1/T)')
        A.set_xscale('log')
        lt = max(np.nanmax(np.abs(m)) * 1e-2, 1e-7)
        A.set_yscale('symlog', linthresh=lt)
        A.axhline(0, color='grey', lw=0.5)
        if r == 0:
            A.set_title(f'$\\partial L/\\partial {NAMES[c]}$', fontsize=14)
        if c == 0:
            A.set_ylabel(f'α = {a}', fontsize=13)
        if r == 4:
            A.set_xlabel('Adam step + 1')
        A.tick_params(labelsize=7)
ax[0, 0].legend(fontsize=7, loc='lower left')
fig.suptitle('Along the real training path (T = 100): simulated gradient vs theory', fontsize=15)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'five_fig2_trajectory.png'), dpi=130)
plt.close(fig)


# ------------------------------------------------------------------ fig 3: scatter, all points
def slog(v):
    return np.sign(v) * np.log10(1 + np.abs(v) / 1e-6)


fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
panels = [('T = 1600 (extrapolated) vs $G_\\infty$', 'rich'), ('T = 100, random points vs $G_\\infty$', 'rand'),
          ('T = 100, all points vs best T=100 theory', 'best')]
for n, (title, kind) in enumerate(panels):
    A = ax[n]
    for c in range(5):
        xs, ys = [], []
        if kind == 'rich':
            for th, d in rich.items():
                xs.append(d['theory'][c]); ys.append(d['extrap'][c])
        elif kind == 'rand':
            for k in S:
                if k.startswith('random') and k in ginf:
                    xs.append(ginf[k][c]); ys.append(S[k][0][c])
        else:
            for k in S:
                if S[k] is None or not (k.startswith('traj') or k.startswith('random')):
                    continue
                th = gsm.get(k) if k in gsm else gfin.get(k)
                if th is not None:
                    xs.append(th[c]); ys.append(S[k][0][c])
        A.plot(slog(np.array(xs)), slog(np.array(ys)), 'o', color=COL[c], ms=5, alpha=.8, label=f'${NAMES[c]}$')
    lim = [-4.5, 4.5]
    A.plot(lim, lim, 'k-', lw=0.8)
    A.set_xlim(lim); A.set_ylim(lim)
    tk = [-4, -2, 0, 2, 4]
    A.set_xticks(tk); A.set_yticks(tk)
    lab = ['$-10^{-2}$', '$-10^{-4}$', '0', '$10^{-4}$', '$10^{-2}$']
    A.set_xticklabels(lab); A.set_yticklabels(lab)
    A.set_xlabel('theory (no simulation)'); A.set_ylabel('simulation')
    A.set_title(title)
    A.grid(alpha=.3)
ax[0].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'five_fig3_scatter.png'), dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ summary tables
rows = {}
for k in S:
    if not (k.startswith('traj') or k.startswith('random')):
        continue
    m, se = S[k]
    d = dict(sim=m.tolist(), se=se.tolist())
    for nm, src in (('ginf', ginf), ('finT', gfin), ('small', gsm)):
        if k in src:
            d[nm] = src[k].tolist()
            d['z_' + nm] = ((m - src[k]) / np.maximum(se, 1e-15)).tolist()
            d['rel_' + nm] = (np.abs(m - src[k]) / np.maximum(np.abs(m), 1e-12)).tolist()
    rows[k] = d
summary['points'] = rows
json.dump(summary, open(os.path.join(R, 'figure_summary.json'), 'w'), indent=1)
print('tsweep Richardson z (per theta, 5 comps):')
for th, d in rich.items():
    print(f'  {th:24s}', ' '.join(f'{z:+6.2f}' for z in d['z']), '  rel', ' '.join(f'{x:.3f}' for x in d['rel']))
print('n finT', len(gfin), 'n small', len(gsm))
