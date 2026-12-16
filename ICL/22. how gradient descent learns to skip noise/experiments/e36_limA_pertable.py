"""
E36 limA -- per-ORBIT test of G_inf against the sim agent's per-table T-sweep (runs/e36_field/sim/pertable_tsweep_*.npz).

Theory per table = absorption-weighted mix of per-class G_inf; averaged over each of the 66 relabelling orbits.
Simulation per orbit: pooled per-table sums (sg, sg2, cnt) at the largest T, and the 1/T-Richardson value 2 G_T - G_{T/2}.
Writes runs/e36_field/limA/pertable.json; prints per point the chi^2 / dof over the 66 orbits per component.
"""
import glob, json, os, sys
import numpy as np
from e36_limA_core import class_decomposition, class_eval, orbits

HERE = os.path.dirname(os.path.abspath(__file__))
E36 = os.path.join(HERE, '..', 'runs', 'e36_field')
NM = ('p', 'a1', 'a2', 'b2', 'c2')
KW = dict(h=0.01, hr=0.01, budget=3000, key_budget=4000, tol=1e-7)


def orbit_stats(f, ids, n_orb):
    d = np.load(f)
    cnt, sg, sg2 = d['cnt'], d['sg'], d['sg2']
    C = np.bincount(ids, cnt, n_orb)
    m = np.stack([np.bincount(ids, sg[:, c], n_orb) for c in range(5)], 1) / C[:, None]
    m2 = np.stack([np.bincount(ids, sg2[:, c], n_orb) for c in range(5)], 1) / C[:, None]
    se = np.sqrt(np.maximum(m2 - m ** 2, 0) / C[:, None])
    return m, se, int(d['T'])


def main():
    mats, W = class_decomposition()
    reps, counts, ids = orbits()
    n_orb = len(reps)
    out = {}
    for base in sorted({os.path.basename(f).rsplit('_T', 1)[0] for f in glob.glob(os.path.join(E36, 'sim', 'pertable_tsweep_*.npz'))}):
        files = sorted(glob.glob(os.path.join(E36, 'sim', base + '_T*.npz')), key=lambda f: int(f.rsplit('_T', 1)[1][:-4]))
        if len(files) < 2:
            continue
        d0 = np.load(files[-1])
        theta, alpha = d0['theta'].astype(float), float(d0['alpha'])
        cG = np.array([class_eval(P, alpha, theta, **KW)['G'] for P in mats])
        tG = W @ cG
        oG = np.stack([np.bincount(ids, tG[:, c], n_orb) for c in range(5)], 1) / counts[:, None]
        mT, seT, T = orbit_stats(files[-1], ids, n_orb)
        mH, seH, TH = orbit_stats(files[-2], ids, n_orb)
        rich = 2 * mT - mH if TH * 2 == T else mT + (mT - mH) * TH / (T - TH)
        se_r = np.sqrt((T / (T - TH)) ** 2 * seT ** 2 + (TH / (T - TH)) ** 2 * seH ** 2)
        rec = dict(theta=theta.tolist(), alpha=alpha, T=T, TH=TH, chi2_T={}, chi2_rich={}, ss_theory={}, corr={})
        print(f'{base}  alpha={alpha} theta={np.round(theta, 3)}  orbits={n_orb}')
        for c in range(5):
            if np.all(seT[:, c] == 0):
                continue
            z1 = (mT[:, c] - oG[:, c]) / np.maximum(seT[:, c], 1e-30)
            z2 = (rich[:, c] - oG[:, c]) / np.maximum(se_r[:, c], 1e-30)
            rec['chi2_T'][NM[c]] = float((z1 ** 2).mean()); rec['chi2_rich'][NM[c]] = float((z2 ** 2).mean())
            rec['corr'][NM[c]] = float(np.corrcoef(rich[:, c], oG[:, c])[0, 1])
            rec['ss_theory'][NM[c]] = float(oG[:, c].std())
            print(f'   {NM[c]:2s}: chi2/dof at T={T}: {(z1**2).mean():8.2f}   Richardson(T,{TH}): {(z2**2).mean():6.2f}  '
                  f'corr(orbit theory, orbit sim-rich) {rec["corr"][NM[c]]:+.3f}  spread of theory {oG[:, c].std():.2e}', flush=True)
        rec['orbit_theory'] = oG.tolist(); rec['orbit_sim_T'] = mT.tolist(); rec['orbit_sim_rich'] = rich.tolist()
        rec['orbit_se_rich'] = se_r.tolist()
        out[base] = rec
        json.dump(out, open(os.path.join(E36, 'limA', 'pertable.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
