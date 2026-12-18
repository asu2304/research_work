"""
Figures + summary for Adam vs plain GD, full (93,312) vs reduced (5) model.

  fig_progression_x_<alpha>.png  loss + the five numbers vs step, 4 curves
                                 (colour = optimiser, solid = five-number model, dashed = full model)
  fig_step1.png                  the first update of each of the five numbers, |delta| per optimiser
  fig_overview.png               one panel per number, all alphas, Adam vs GD (full model)
  summary.json                   final losses, first-step updates, onset times
usage: python plot.py <adam_lr> <sgd_lr_five> <sgd_lr_full> [alphas...]
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import five as M

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'runs'); FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
lr_adam, lr_s5, lr_sf = sys.argv[1:4]
alphas = [float(v) for v in sys.argv[4:]] or [0.4, 0.6, 0.8, 1.0]
NAMES = ['$p$ (L1 position slope)', '$a_1$ (L1 noise veto)', '$a_2$ (L2 noise veto)',
         '$b_2$ (induction)', '$c_2$ (state match)']
COL = {'adam': '#1f77b4', 'sgd': '#d62728'}
LAB = {'adam': 'Adam', 'sgd': 'GD'}
runs = {('five', 'adam'): f'five_adam_lr{lr_adam}', ('five', 'sgd'): f'five_sgd_lr{lr_s5}',
        ('full', 'adam'): f'full_adam_lr{lr_adam}', ('full', 'sgd'): f'full_sgd_lr{lr_sf}',
        ('fivepre', 'sgd'): f'five_sgd_lr{lr_sf}_precond'}   # five numbers, GD with lr/N_k measured on full


def load(model, opt, a):
    f = os.path.join(R, runs[(model, opt)], f'traj_x_{M.afmt(a)}.npz')
    return np.load(f) if os.path.exists(f) else None


def onset(x, frac=0.5):
    """first step at which |x| reaches frac of its final |value|"""
    tgt = frac * abs(x[-1])
    hit = np.nonzero(np.abs(x) >= tgt)[0]
    return int(hit[0]) if len(hit) and tgt > 0 else None


summary = {}
for a in alphas:
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.2)); ax = ax.ravel()
    summary[str(a)] = {}
    for (model, opt), tag in runs.items():
        d = load(model, opt, a)
        if d is None:
            continue
        th, tr = d['theta'], d['train']; st = np.arange(len(tr)); ls = {'five': '-', 'full': '--', 'fivepre': ':'}[model]
        lab = f'{LAB[opt]}, ' + {'five': '5 numbers', 'full': 'full model',
                                  'fivepre': '5 numbers, lr/$N_k$ of full'}[model]
        ax[0].plot(st[1:], tr[1:], ls, color=COL[opt] if model != 'fivepre' else 'k', lw=1.8 if model != 'fivepre' else 2.2, label=lab)
        for k in range(5):
            ax[k + 1].plot(st[1:], th[1:, k], ls, color=COL[opt] if model != 'fivepre' else 'k', lw=1.8 if model != 'fivepre' else 2.2, label=lab)
        summary[str(a)][f'{model}_{opt}'] = dict(
            final_train=float(tr[-1]), final_test=float(d['test'][-1]), final_five=th[-1].round(4).tolist(),
            step1_update=th[1].round(6).tolist(),
            onset50={n: onset(th[:, k]) for k, n in enumerate(M.NAMES)},
            loss_at={str(s): float(tr[s]) for s in (1, 10, 100, 1000) if s < len(tr)})
    ax[0].axhline(M.ideal_ce(a), color='k', lw=0.8, ls=':', label='ideal-$\\alpha$')
    ax[0].set_title('train loss'); ax[0].set_ylabel('CE (nats)')
    for k in range(5):
        ax[k + 1].set_title(NAMES[k]); ax[k + 1].axhline(0, color='k', lw=0.5)
    for x_ in ax:
        x_.set_xscale('log'); x_.set_xlabel('step'); x_.grid(alpha=0.25)
    ax[0].legend(fontsize=9)
    fig.suptitle(f'Adam vs plain GD from zero init, $\\alpha$ = {a}   '
                 f'(solid: 5-number model, dashed: full 93,312-entry model, dotted: 5-number GD with full-model per-number rates)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f'fig_progression_x_{M.afmt(a)}.png'), dpi=140); plt.close(fig)

# first step: how much each number moves at step 1 (full model read-off)
fig, axs = plt.subplots(1, len(alphas), figsize=(4 * len(alphas), 3.6), squeeze=False)
for j, a in enumerate(alphas):
    w = 0.16
    for i, ((model, opt), _) in enumerate(runs.items()):
        s = summary[str(a)].get(f'{model}_{opt}')
        if s is None:
            continue
        v = np.abs(np.array(s['step1_update'])) + 1e-12
        axs[0, j].bar(np.arange(5) + (i - 2) * w, v, w, color=COL[opt], alpha=1.0 if model == 'five' else 0.5,
                      hatch='' if model == 'five' else '//', label=f'{LAB[opt]}, {model}')
    axs[0, j].set_yscale('log'); axs[0, j].set_xticks(range(5)); axs[0, j].set_xticklabels(M.NAMES)
    axs[0, j].set_title(f'|move at step 1|, $\\alpha$={a}')
axs[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_step1.png'), dpi=140); plt.close(fig)

json.dump(dict(runs={f"{m}_{o}": t for (m, o), t in runs.items()}, alphas=alphas, results=summary), open(os.path.join(HERE, 'summary.json'), 'w'), indent=1)
for a in alphas:
    print(f'alpha={a}')
    for k, s in summary[str(a)].items():
        print(f'  {k:>10}: train {s["final_train"]:.5f} test {s["final_test"]:.5f} five {s["final_five"]} '
              f'| step1 {s["step1_update"]} | onset50 {s["onset50"]}')
