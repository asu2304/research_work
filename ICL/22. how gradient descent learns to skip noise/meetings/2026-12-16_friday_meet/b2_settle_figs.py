"""Figures for b2_settle_lemma2/3_proof.pdf, from b2_settle_lemmas_check.json (run that first)."""
import json, os
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', os.path.expanduser('~/.cache/ashu_tmp'))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
D = {r['alpha']: r for r in json.load(open(os.path.join(H, 'b2_settle_lemmas_check.json')))['real']}
C = ['#257de0', '#f47230', '#00b894']
TXT, GRID = '#191919', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#999999', 'axes.labelcolor': TXT,
                     'xtick.color': '#666666', 'ytick.color': '#666666'})

# Fig 1: t * dL/db2 divided by |Kcost - Kgain|  ->  +1 (finite optimum) or -1 (drift)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for col, a in zip(C, (0.4, 0.6, 0.8)):
    r = D[a]; g = np.array(r['grid']); y = np.array(r['tdL_grid']) / abs(r['Kdiff'])
    m = g >= 4
    ax.plot(g[m], y[m], color=col, lw=2)
    ax.axvline(r['B0_certified'], color=col, lw=1, ls=':')
    lab = 'finite optimum' if r['Kdiff'] > 0 else 'drifts'
    off = {0.4: 0.3, 0.6: -0.3}.get(a, 0.0)
    ax.text(40.3, y[-1] + off, f'α={a} ({lab})', color=TXT, va='center', fontsize=9)
ax.axhline(1, color='#999999', lw=0.8, ls='--'); ax.axhline(-1, color='#999999', lw=0.8, ls='--')
ax.axhline(0, color='#666666', lw=0.8)
ax.set_xlim(4, 52); ax.set_ylim(-4.2, 2.2)
ax.set_xlabel('$b_2$'); ax.set_ylabel(r'$e^{b_2}\,\partial_{b_2}L\ /\ |K_{cost}-K_{gain}|$')
ax.grid(color=GRID, lw=0.6); ax.spines[['top', 'right']].set_visible(False)
ax.set_title('Exact derivative of the count-model loss, rescaled. Dotted: certified threshold $B_0$.', fontsize=9, color=TXT)
fig.tight_layout(); fig.savefig(os.path.join(H, 'b2_settle_fig1_derivative.png'), dpi=180)

# Fig 2: count-model loss minus its minimum, small multiples, with where GD sits
fig, axs = plt.subplots(1, 4, figsize=(10, 3.3), sharey=False)
for ax, a in zip(axs, (0.2, 0.4, 0.6, 0.8)):
    r = D[a]; g = np.array(r['grid']); L = 1000 * (np.array(r['L_c2adam']) - min(r['L_c2adam']))
    ax.plot(g, L, color=C[0], lw=2)
    ax.axvline(r['b2_adam_1000'], color=C[1], lw=1.5, ls='--')
    ax.axvline(r['b2_gd_final'], color=C[2], lw=1.5, ls=':')
    top = max(10.0, 1.4 * L[-1]); ax.set_ylim(0, top); ax.set_xlim(0, 40); ax.set_title(f'α = {a}', fontsize=10, color=TXT)
    ax.grid(color=GRID, lw=0.6); ax.spines[['top', 'right']].set_visible(False); ax.set_xlabel('$b_2$')
axs[0].set_ylabel('loss − min  (millinats)')
axs[0].plot([], [], color=C[0], lw=2, label='count model')
axs[0].plot([], [], color=C[1], lw=1.5, ls='--', label='Adam $b_2$ (step 1000)')
axs[0].plot([], [], color=C[2], lw=1.5, ls=':', label='plain GD $b_2$ (step 3000)')
fig.legend(*axs[0].get_legend_handles_labels(), fontsize=9, frameon=False, loc='lower center', ncol=3)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(H, 'b2_settle_fig2_profiles.png'), dpi=180)
print('ok')
