"""E36 limB: compare runs/e36_field/limB/ginf_points.json with
  (a) the simulation (sim/results.json): tsweep -> extrapolation G_T = G_inf + c/T fitted on T in {400,800,1600}
      (weighted LS), z = (G_inf_limB - G_inf_sim_extrap)/se ;  traj/random at T=100: the raw finite-T gap.
  (b) limA (limA/ginf_points.json) when present: max |G_limB - G_limA|.
Writes runs/e36_field/limB/compare.json and prints tables."""
import os, json, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs', 'e36_field')
B = json.load(open(os.path.join(D, 'limB', 'ginf_points.json')))
S = json.load(open(os.path.join(D, 'sim', 'results.json')))
Apath = os.path.join(D, 'limA', 'ginf_points.json')
A = json.load(open(Apath)) if os.path.exists(Apath) else None
np.set_printoptions(precision=6, suppress=False, linewidth=170)
out = dict(tsweep={}, finiteT={}, limA={})
print('=== tsweep: G_inf(limB) vs sim extrapolated (fit a + c/T on T=400,800,1600) ===')
for a in (0.6, 0.8):
    for s in (20, 100, 1000):
        ids = [f'tsweep_a{a}_s{s}_T{T}' for T in (100, 200, 400, 800, 1600)]
        if not all(i in S for i in ids) or ids[0] not in B:
            continue
        Ts = np.array([400, 800, 1600.]); X = np.stack([np.ones(3), 1 / Ts], 1)
        m = np.array([S[i]['mean'] for i in ids[2:]]); se = np.array([S[i]['se'] for i in ids[2:]])
        ext, ese = [], []
        for k in range(5):
            w = 1 / np.maximum(se[:, k], 1e-12) ** 2
            XtW = X.T * w; cov = np.linalg.inv(XtW @ X); beta = cov @ XtW @ m[:, k]
            ext.append(beta[0]); ese.append(np.sqrt(cov[0, 0]))
        ext, ese = np.array(ext), np.array(ese)
        # free-exponent extrapolation G_T = a + c T^-beta through T = 400, 800, 1600 (beta per component)
        d1, d2 = m[1] - m[0], m[2] - m[1]
        with np.errstate(all='ignore'):
            r = np.where(np.abs(d2) > 2 * np.hypot(se[1], se[2]), d1 / d2, np.nan)
            beta = np.where(r > 1, np.log2(r), np.nan)
            ext2 = np.where(np.isfinite(beta), m[2] + d2 / (r - 1), ext)
        g = np.array(B[ids[0]]['G'])
        z = np.where(ese > 0, (g - ext) / np.maximum(ese, 1e-30), 0)
        out['tsweep'][f'a{a}_s{s}'] = dict(G_limB=g.tolist(), sim_T1600=m[-1].tolist(), sim_extrap=ext.tolist(),
                                          sim_extrap_se=ese.tolist(), z=z.tolist(), rel=((g - ext) / np.abs(ext)).tolist(),
                                          sim_extrap_powerlaw=ext2.tolist(), beta=beta.tolist(),
                                          z_powerlaw=((g - ext2) / np.maximum(ese, 1e-30)).tolist())
        print(f'a={a} step={s}\n  limB G_inf  {g}\n  sim T=1600  {m[-1]}\n  sim extrap  {ext}\n  se          {ese}\n  z           {np.round(z, 2)}\n  extrap a+cT^-b {ext2}  (beta {np.round(beta, 2)})\n  z (powerlaw)   {np.round((g - ext2) / ese, 2)}')
print('\n=== traj/random: G_inf(limB) vs sim at T=100 (finite-T gap, not an error) ===')
for pid, b in B.items():
    if pid.startswith('tsweep') or pid not in S or 'G' not in b:
        continue
    g = np.array(b['G']); m = np.array(S[pid]['mean']); se = np.array(S[pid]['se'])
    out['finiteT'][pid] = dict(G_limB=g.tolist(), sim_T100=m.tolist(), se=se.tolist(), sign_agree=(np.sign(g) == np.sign(m)).tolist())
    print(pid, 'limB', g, '\n   ', ' ' * len(pid), 'sim ', m, 'sign agree', int((np.sign(g) == np.sign(m)).sum()), '/5')
if A is not None:
    print('\n=== limB vs limA ===')
    mx = 0
    for pid, b in B.items():
        if pid in A and 'G' in A[pid] and 'G' in b:
            d = np.array(b['G']) - np.array(A[pid]['G'])
            out['limA'][pid] = dict(diff=d.tolist(), maxabs=float(np.abs(d).max()),
                                    rel=float(np.abs(d).max() / max(np.abs(b['G']).max(), 1e-30)))
            mx = max(mx, np.abs(d).max())
            print(pid, 'max|diff| %.2e  rel %.2e' % (np.abs(d).max(), out['limA'][pid]['rel']))
    print('overall max |G_limB - G_limA| = %.3e over %d points' % (mx, len(out['limA'])))
json.dump(out, open(os.path.join(D, 'limB', 'compare.json'), 'w'), indent=1)
