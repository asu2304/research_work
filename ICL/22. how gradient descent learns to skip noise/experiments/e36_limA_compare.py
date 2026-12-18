"""
E36 limA -- compare G_inf (runs/e36_field/limA/ginf_points.json) with simulation (runs/e36_field/sim/results.json)
and with limB (runs/e36_field/limB/*.json if present). Writes runs/e36_field/limA/compare.json and prints tables.

  * traj / random (T=100): the pure limit vs simulation: gap G_100 - G_inf, z = gap / sqrt(se^2 + err^2)
  * tsweep: G_T - G_inf for T = 100..1600 and T * (G_T - G_inf) (constant if the gap is c/T); fit
    G_T = G_inf + c1/T + c2/T^2 by weighted least squares with G_inf fixed, and with G_inf free (G_inf_fit).
"""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E36 = os.path.join(HERE, '..', 'runs', 'e36_field')
NM = ('p', 'a1', 'a2', 'b2', 'c2')


def main():
    gi = json.load(open(os.path.join(E36, 'limA', 'ginf_points.json')))
    sim = json.load(open(os.path.join(E36, 'sim', 'results.json')))
    out = dict(points={}, tsweep={})
    print('=== T=100 points: simulation vs pure limit (per component: sim, Ginf, z) ===')
    for pid, g in gi.items():
        if pid.startswith('tsweep') or pid not in sim:
            continue
        s = sim[pid]
        m, se = np.array(s['mean']), np.array(s['se'])
        G, err = np.array(g['G']), np.array(g['err'])
        gap = m - G
        z = gap / np.sqrt(se ** 2 + err ** 2 + 1e-30)
        rel = np.abs(gap) / (np.abs(m) + 1e-12)
        out['points'][pid] = dict(alpha=g['alpha'], theta=g['theta'], sim=m.tolist(), se=se.tolist(), Ginf=G.tolist(),
                                  err=err.tolist(), gap=gap.tolist(), z=z.tolist(), rel_gap=rel.tolist(),
                                  L_sim=s.get('loss'), L_inf=g['L'],
                                  sign_agree=[bool(np.sign(a) == np.sign(b)) for a, b in zip(m, G)])
        print(f"{pid:16s} L {s.get('loss', float('nan')):.4f}/{g['L']:.4f}  " +
              '  '.join(f"{NM[c]} {m[c]:+.2e}/{G[c]:+.2e}" for c in range(5)))
    print('\n=== T-sweep: T*(G_T - G_inf) per component (constant <=> 1/T gap) ===')
    groups = {}
    for pid, s in sim.items():
        if pid.startswith('tsweep'):
            base = pid.rsplit('_T', 1)[0]
            groups.setdefault(base, []).append((s['T'], s))
    for base, lst in sorted(groups.items()):
        lst.sort(key=lambda t: t[0])
        g = gi.get(base + '_T100') or next((gi[k] for k in gi if k.startswith(base)), None)
        if g is None:
            continue
        G, err = np.array(g['G']), np.array(g['err'])
        Ts = np.array([t for t, _ in lst], float)
        M = np.array([s['mean'] for _, s in lst]); SE = np.array([s['se'] for _, s in lst])
        rec = dict(theta=g['theta'], alpha=g['alpha'], Ginf=G.tolist(), err=err.tolist(), T=Ts.tolist(),
                   G_T=M.tolist(), se=SE.tolist(), T_gap=((M - G) * Ts[:, None]).tolist(), fit={})
        print(f"{base}  Ginf {np.array2string(G, precision=6)}  (err {np.array2string(err, precision=1)})")
        for i, T in enumerate(Ts):
            print(f"   T={int(T):5d}  G_T {np.array2string(M[i], precision=6)}  T*gap {np.array2string((M[i]-G)*T, precision=4)}")
        for c in range(5):
            if SE[:, c].max() == 0 and np.all(M[:, c] == 0):
                continue
            w = 1 / (SE[:, c] ** 2 + 1e-14)
            # free fit: G_T = A + c1/T + c2/T^2
            X = np.stack([np.ones_like(Ts), 1 / Ts, 1 / Ts ** 2], 1)
            Wm = np.diag(w)
            try:
                coef = np.linalg.solve(X.T @ Wm @ X, X.T @ Wm @ M[:, c])
                cov = np.linalg.inv(X.T @ Wm @ X)
                rec['fit'][NM[c]] = dict(Ginf_fit=coef[0], Ginf_fit_se=float(np.sqrt(cov[0, 0])), c1=coef[1], c2=coef[2],
                                         z_vs_limA=float((coef[0] - G[c]) / np.sqrt(cov[0, 0] + err[c] ** 2)))
            except np.linalg.LinAlgError:
                pass
        if rec['fit']:
            print('   free fit A + c1/T + c2/T^2:  ' + '  '.join(
                f"{k}: A={v['Ginf_fit']:+.3e}+-{v['Ginf_fit_se']:.1e} (z {v['z_vs_limA']:+.1f})" for k, v in rec['fit'].items()))
        out['tsweep'][base] = rec
    # limB, if available
    lb = {}
    for f in glob.glob(os.path.join(E36, 'limB', 'ginf_points*.json')):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, dict) and ('G' in v or 'Ginf' in v or 'G_inf' in v) and k in gi:
                    lb[k] = np.array(v.get('G', v.get('Ginf', v.get('G_inf'))), float)
    if lb:
        print('\n=== limA vs limB ===')
        out['limB'] = {}
        for k, v in sorted(lb.items()):
            G = np.array(gi[k]['G'])
            if v.shape != G.shape:
                continue
            d = v - G
            out['limB'][k] = dict(limA=G.tolist(), limB=v.tolist(), diff=d.tolist())
            print(f"{k:16s} max|diff| {np.abs(d).max():.2e}   limA {np.array2string(G, precision=6)}  limB {np.array2string(v, precision=6)}")
    json.dump(out, open(os.path.join(E36, 'limA', 'compare.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
