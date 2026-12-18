"""Checks of the delay proposition against the existing runs and the N_p sweep.
Reads ../constants.json (constants.py), ../../../runs/*, ../runs/Np*/; writes ../checks.json and ../fig_delay.pdf/png.
"""
import json, os, math
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AVS = os.path.dirname(os.path.dirname(HERE))            # adam vs sgd/
C = json.load(open(os.path.join(HERE, 'constants.json')))
MET = json.load(open(os.path.join(AVS, 'metric.json')))
ETA, ETA_S = 30.0, 1 / math.sqrt(108)
EPS = (0.01, 0.03, 0.1)
out = {}

def consts(a, a2='0.0'):
    c = C[a][a2]; return c['P_b'], c['P_c'], c['kappa_b'], c['kappa_c']

def Kp(a, N, a2='0.0'):
    Pb, Pc, kb, kc = consts(a, a2); return kb * Pb / N[3] + kc * Pc / N[4]

def p_pred(t, a, N, a2='0.0'):          # Euler: p_t = eta^2 K t(t-1) / (2 N_p)
    return ETA ** 2 * Kp(a, N, a2) * t * (t - 1) / (2 * N[0])

def t_pred(eps, a, N, a2='0.0'):
    c = ETA ** 2 * Kp(a, N, a2) / N[0]; return 0.5 + math.sqrt(0.25 + 2 * eps / c)

def onset(p, eps):
    i = np.nonzero(p >= eps)[0]; return int(i[0]) if len(i) else None

def band(eps, a, N):                    # prediction range over a2 in [-5, 0]
    ts = [t_pred(eps, a, N, k) for k in C[a]]; return min(ts), max(ts)

# ---------------------------------------------------------------- (a) existing runs
runs = {}
for a in ('0.4', '0.6', '0.8', '1.0'):
    pre = np.load(os.path.join(AVS, 'runs', 'five_sgd_lr30_precond', f'traj_x_{a}.npz'))
    Npre = [float(v) for v in pre['N']]
    rows = MET[f'full_sgd_lr30_{a}']['rows']
    early = np.array([r['N'] for r in rows if 1 <= r['step'] <= 50])
    Nfull_early = [float(np.nanmedian(early[:, k])) for k in range(5)]
    Nfull_med = [float(v) for v in MET[f'full_sgd_lr30_{a}']['N_median']]
    for tag, N in (('five_sgd_lr30_precond', Npre), ('full_sgd_lr30', Nfull_early),
                   ('five_adam_lr1', None), ('full_adam_lr1', None)):
        d = np.load(os.path.join(AVS, 'runs', tag, f'traj_x_{a}.npz')); th = d['theta']
        r = dict(N=N)
        if N is not None:
            Pb = consts(a)[0]
            r['b2'] = {t: [float(th[t, 3]), ETA * Pb * t / N[3]] for t in (1, 10, 50, 100)}
            r['p'] = {t: [float(th[t, 0]), p_pred(t, a, N)] for t in (10, 50, 100, 200, 300)}
            # semi-analytic: gating sum with the run's own b2, c2 and the constants at 0
            Pb, Pc, kb, kc = consts(a)
            semi = np.concatenate([[0], np.cumsum(ETA / N[0] * (kb * th[:-1, 3] + kc * th[:-1, 4]))])
            r['p_semi'] = {t: float(semi[t]) for t in (100, 300, 1000)}
            r['onset'] = {e: [onset(th[:, 0], e), t_pred(e, a, N), band(e, a, N)] for e in EPS}
            if tag == 'full_sgd_lr30':
                r['N_median'] = Nfull_med
                r['onset_medN'] = {e: t_pred(e, a, Nfull_med) for e in EPS}
        else:
            r['p'] = {t: float(th[t, 0]) for t in (1, 2, 3, 4, 5, 10)}
            r['onset'] = {e: [onset(th[:, 0], e), 1 + math.ceil(e / ETA_S - 1e-12)] for e in EPS + (0.3, 1.0)}
        runs[f'{tag}_{a}'] = r
out['runs'] = runs

# ---------------------------------------------------------------- (b) N_p sweep, alpha = 0.6
NPS = ('1e2', '1e3', '1e4', '1e5', '1e6')
sweep = {}
traj = {}
for s in NPS:
    f = os.path.join(HERE, 'runs', f'Np{s}', 'five_sgd_lr30_precond', 'traj_x_0.6.npz')
    if not os.path.exists(f):
        continue
    d = np.load(f); N = [float(v) for v in d['N']]; th = d['theta']; traj[s] = (N, th)
    sweep[s] = dict(N=N, onset={e: [onset(th[:, 0], e), t_pred(e, '0.6', N), band(e, '0.6', N)] for e in EPS},
                    b2_at_onset={e: (float(th[onset(th[:, 0], e), 3]) if onset(th[:, 0], e) else None) for e in EPS})
for e in EPS:                                          # log-log slope of onset vs N_p (where measured)
    xs = [math.log(traj[s][0][0]) for s in traj if sweep[s]['onset'][e][0]]
    ys = [math.log(sweep[s]['onset'][e][0]) for s in traj if sweep[s]['onset'][e][0]]
    if len(xs) >= 2:
        sweep[f'slope_eps{e}'] = float(np.polyfit(xs, ys, 1)[0])
        sweep[f'slope_eps{e}_pairs'] = [float((ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])) for i in range(len(xs) - 1)]
out['sweep'] = sweep
SL = {}
for a in ('0.4', '0.6', '0.8'):
    d = np.load(os.path.join(AVS, 'runs', 'five_sgd_lr30_precond', f'traj_x_{a}.npz')); th = d['theta']; g = d['gnorm']
    Np = float(d['N'][0]); eps = th[-1, 0] / 2; t_on = onset(th[:, 0], eps)
    gmax = float(np.abs(g[:t_on, 0]).max())
    fa = np.load(os.path.join(AVS, 'runs', 'five_adam_lr1', f'traj_x_{a}.npz'))['theta'][:, 0]
    SL[a] = dict(eps=float(eps), measured=t_on, gmax=gmax, bound=eps * Np / (ETA * gmax),
                 sqrt_law=t_pred(eps, a, [float(v) for v in d['N']]), adam_same_eps=onset(fa, eps))
    print('speed limit', a, SL[a])
out['speed_limit'] = SL
json.dump(out, open(os.path.join(HERE, 'checks.json'), 'w'), indent=1, default=str)

# ---------------------------------------------------------------- printout
for k, r in runs.items():
    print(k)
    for kk, v in r.items():
        print('   ', kk, v)
print('sweep')
for k, v in sweep.items():
    print('   ', k, v)

# ---------------------------------------------------------------- figure
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#888', 'axes.labelcolor': '#222', 'xtick.color': '#555', 'ytick.color': '#555'})
BLUES = {'1e2': '#9dc8f7', '1e3': '#6aabf1', '1e4': '#257de0', '1e5': '#1757ac', '1e6': '#0e3d7e'}
ORANGE = '#f47230'
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
t = np.arange(1, 3001)
# (A) p(t): preconditioned GD sweep vs prediction, and Adam
for s, (N, th) in traj.items():
    ax[0].loglog(t, np.maximum(th[1:, 0], 1e-12), color=BLUES[s], lw=1.6)
    ax[0].loglog(t[t < 2000], p_pred(t[t < 2000], '0.6', N), color=BLUES[s], lw=1, ls=(0, (3, 2)))
    yl = {'1e2': 6.0, '1e3': 2.2, '1e4': 0.75}.get(s, th[-1, 0])
    ax[0].text(3200, yl, rf'$N_p=10^{{{s[-1]}}}$', color='#333', fontsize=7, va='center')
ad = np.load(os.path.join(AVS, 'runs', 'five_adam_lr1', 'traj_x_0.6.npz'))['theta'][:, 0]
ax[0].loglog(t[:200], np.maximum(ad[1:201], 1e-12), color=ORANGE, lw=1.6)
ax[0].loglog(t[1:200], ETA_S * (t[1:200] - 1), color=ORANGE, lw=1, ls=(0, (3, 2)))
ax[0].text(1.5, 2.5, 'Adam', color='#333', fontsize=7)
ax[0].set_ylim(1e-6, 20); ax[0].set_xlim(1, 3000)
ax[0].set_xlabel('step $t$'); ax[0].set_ylabel('layer-1 recency $p$ (logits)')
ax[0].set_title('A. $p(t)$: solid measured, dashed predicted', fontsize=8.5, loc='left')
# (B) onset vs N_p
for e, mk in zip(EPS, ('o', 's', '^')):
    xs = [traj[s][0][0] for s in traj]; meas = [sweep[s]['onset'][e][0] for s in traj]
    pred = [sweep[s]['onset'][e][1] for s in traj]
    ax[1].loglog(xs, pred, color='#888', lw=1, ls=(0, (3, 2)))
    ax[1].loglog([x for x, m in zip(xs, meas) if m], [m for m in meas if m], marker=mk, ms=5, lw=0,
                 color='#257de0', label=rf'$\varepsilon={e}$')
    ax[1].axhline(1 + math.ceil(e / ETA_S), color=ORANGE, lw=1, ls=(0, (1, 2)))
ax[1].text(1.2e2, 3.3, 'sign descent (Adam)', color='#333', fontsize=7)
ax[1].set_xlabel('$N_p$'); ax[1].set_ylabel(r'onset $t(\varepsilon)$: first step with $p\geq\varepsilon$')
ax[1].legend(frameon=False, fontsize=7, loc='upper left')
ax[1].set_title('B. onset: markers measured, dashed $\\propto\\sqrt{N_p}$', fontsize=8.5, loc='left')
# (C) collapse: N_p p(t)/eta
for s, (N, th) in traj.items():
    ax[2].loglog(t, np.maximum(N[0] * th[1:, 0] / ETA, 1e-9), color=BLUES[s], lw=1.6)
ax[2].loglog(t, ETA * Kp('0.6', traj['1e4'][0]) * t * (t - 1) / 2, color='#888', lw=1, ls=(0, (3, 2)))
ax[2].set_xlabel('step $t$'); ax[2].set_ylabel(r'$N_p\,p(t)/\eta$')
ax[2].set_ylim(1e-3, 1e5)
ax[2].text(1.3, 3e3, '$N_p=10^2,\\dots,10^6$ (light to dark)\ndashed: $\\eta K\\,t(t-1)/2$', color='#333', fontsize=7)
ax[2].set_title('C. collapse: $N_p p/\\eta = G(t)$ while $p$ small', fontsize=8.5, loc='left')
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, f'fig_delay.{ext}'), dpi=200)
