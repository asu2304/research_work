"""Figures for middle_lemma1_proof.pdf and middle_lemma4_proof.pdf (reads runs/main only)."""
import math, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
HERE = os.path.dirname(os.path.abspath(__file__))
eta = 1 / math.sqrt(108)
names = ['$p$', '$a_1$', '$a_2$', '$b_2$', '$c_2$']
cols = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c', '#9467bd']
first = {0.2: ('p', 11), 0.8: ('c2', 13)}

# fig 1: Adam trajectory vs the sign-descent line
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, a in zip(axs, (0.2, 0.8)):
    TH = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{a}.npz'))['theta']
    K = 30; k = np.arange(K + 1)
    s = np.array([1, -1, -1, 1, 1.])
    sd = np.stack([np.r_[0, k[1:] - 1], -np.r_[0, k[1:] - 1], -k, k, k], 1)
    for i in range(5):
        ax.plot(k, sd[:, i], '--', color=cols[i], lw=1)
        ax.plot(k, TH[:K + 1, i] / eta, '-', color=cols[i], lw=2, label=names[i])
    n, k1 = first[a]
    ax.axvline(k1, color='k', lw=0.8, ls=':')
    ax.text(k1 + 0.3, 24, f'first turn of the\ngradient: ${n[0]}' + (f'_{n[1]}$' if len(n) > 1 else '$') + f' at step {k1}', fontsize=9)
    ax.set_title(rf'$\alpha={a}$')
    ax.set_xlabel('step $k$'); ax.set_ylabel(r'coordinate / $\eta$   ($\eta=1/\sqrt{108}$ logits)')
    ax.grid(alpha=0.3); ax.set_xlim(0, K)
axs[0].legend(loc='lower left', ncol=5, fontsize=9)
fig.suptitle(r'solid = Adam (runs/main);  dashed = the sign-descent line $\theta_{SD}(k)$', fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'middle_fig1_line.png'), dpi=150)

# fig 4: horizon H = 1 + |a1|/p along Adam's runs
fig, ax = plt.subplots(figsize=(8, 4.2))
for a, c in zip((0.2, 0.4, 0.6, 0.8, 0.9), ('#08306b', '#2171b5', '#6baed6', '#fd8d3c', '#d94801')):
    TH = np.load(os.path.join(F22, 'runs', 'main', f'traj_x_{a}.npz'))['theta']
    k = np.arange(2, len(TH)); H = 1 + np.abs(TH[2:, 1]) / TH[2:, 0]
    ax.plot(k, H, color=c, lw=2, label=rf'$\alpha={a}$')
ax.axhline(2, color='k', lw=0.8, ls='--'); ax.text(2.2, 2.15, '$H=2$ (the line)', fontsize=9)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Adam step $k$ (log)'); ax.set_ylabel(r'$H=1+|a_1|/p$ (log)')
ax.set_title('the skip horizon during Adam training (runs/main)'); ax.grid(alpha=0.3, which='both'); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'middle_fig4_horizon.png'), dpi=150)
print('ok')
