"""
E36 small -- early-training expected gradient G_T(theta) at T = 100, no sampling.

For every requested point theta = (p, a1, a2, b2, c2) we run the exact moment DP (e36_small_engine)
at the base point theta0 = (p, 0, 0, 0, 0) and report two estimates:
    'lin0' : G(0) + H(0) theta                             (plain Taylor at theta = 0)
    'linp' : G(theta0) + H(theta0) (theta - theta0)        (exact in p, linear in a1, a2, b2, c2)
both table-averaged (66 relabelling orbits, weighted by orbit size = exact 1296-table average).

Usage:
    python e36_small_points.py base ALPHA P [P ...]      # compute + cache G, H at (p,0,0,0,0)
    python e36_small_points.py traj                      # all traj points with step <= 10 (+ cache)
    python e36_small_points.py compare                   # theory vs runs/e36_field/sim/results.json
Cache: runs/e36_field/small/base/base_a{alpha}_p{p:.6f}.npz (per-orbit G, H, L; sizes)
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
F22 = os.path.abspath(os.path.join(HERE, '..'))
OUT = os.path.join(F22, 'runs', 'e36_field', 'small')
SIM = os.path.join(F22, 'runs', 'e36_field', 'sim')
NAMES = ['p', 'a1', 'a2', 'b2', 'c2']


def base_path(alpha, p):
    return os.path.join(OUT, 'base', f'base_a{alpha:.4f}_p{p:.6f}.npz')


def base(alpha, p, T=100, compute=True):
    """table-averaged G(theta0), H(theta0), L(theta0) at theta0 = (p,0,0,0,0) (cached)"""
    f = base_path(alpha, p)
    if T == 100 and os.path.exists(f):
        d = np.load(f)
        return d['G'], d['H'], d['L'], d['sizes']
    if not compute:
        raise FileNotFoundError(f)
    import e36_small_engine as E
    reps, sizes = E.orbits()
    t0 = time.time()
    r = E.run(p, alpha, T=T, TS=T // 2, tables=reps)
    print(f'   base alpha={alpha} p={p:.4f}: {time.time() - t0:.0f}s', flush=True)
    if T == 100:
        os.makedirs(os.path.dirname(f), exist_ok=True)
        np.savez(f, G=r['G'], H=r['H'], L=r['L'], sizes=sizes, alpha=alpha, p=p)
    return r['G'], r['H'], r['L'], sizes


def avg(x, sizes):
    return np.tensordot(sizes, x, axes=(0, 0)) / sizes.sum()


def predict(theta, alpha, T=100, compute=True):
    theta = np.asarray(theta, float)
    p = round(float(theta[0]), 6)
    G0, H0, L0, sz = base(alpha, 0.0, T, compute)
    Gp, Hp, Lp, _ = base(alpha, p, T, compute)
    G0, H0, Gp, Hp = avg(G0, sz), avg(H0, sz), avg(Gp, sz), avg(Hp, sz)
    d = theta.copy(); d[0] = 0.0
    th0 = theta.copy(); th0[0] = p
    lin0 = G0 + H0 @ np.r_[p, theta[1:]]
    linp = Gp + Hp @ d
    return dict(lin0=lin0, linp=linp, G_base=Gp, H_base=Hp, L_base=float(avg(Lp, sz)), p_base=p)


def traj_points(maxstep=10):
    tp = json.load(open(os.path.join(SIM, 'test_points.json')))
    return [q for q in tp['traj'] if q['step'] <= maxstep]


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'base':
        alpha = float(sys.argv[2])
        for p in sys.argv[3:]:
            base(alpha, round(float(p), 6))
    elif mode == 'traj':
        alphas = [float(a) for a in sys.argv[2:]] or None
        pts = traj_points()
        res = {}
        for q in pts:
            if alphas and q['alpha'] not in alphas:
                continue
            pr = predict(q['theta'], q['alpha'])
            res[q['id']] = dict(alpha=q['alpha'], step=q['step'], theta=q['theta'],
                                **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in pr.items()})
            print(q['id'], np.round(pr['linp'], 5), flush=True)
    elif mode == 'compare':
        sim = json.load(open(os.path.join(SIM, 'results.json')))
        rows, outp = [], {}
        for q in traj_points():
            sid = q['id']
            try:
                pr = predict(q['theta'], q['alpha'], compute=False)
            except Exception as ex:                      # base not computed yet
                continue
            ent = dict(id=sid, alpha=q['alpha'], step=q['step'], T=100, theta=q['theta'],
                       G_linp=pr['linp'].tolist(), G_lin0=pr['lin0'].tolist(), L_base=pr['L_base'],
                       G_base=pr['G_base'].tolist(), H_base=pr['H_base'].tolist(), p_base=pr['p_base'],
                       grad_main=q.get('grad_main'))
            # ---- refinements (e36_small_refine.py): exact in (p, a2) and second order for the p, a1 rows
            th = np.array(q['theta'])
            Hfill = np.array(pr['H_base'])
            fe2 = os.path.join(OUT, 'e2', sid + '.npz')
            fs = os.path.join(OUT, 'second', sid + '.npz')
            est = {'linp': pr['linp'], 'lin0': pr['lin0']}
            if os.path.exists(fe2):
                d2 = np.load(fe2)
                G2, H2 = avg(d2['G'], d2['sizes']), avg(d2['H'], d2['sizes'])
                H2 = np.where(np.isnan(H2), Hfill, H2)            # (b2,b2),(b2,c2),(c2,c2) from a2 = 0
                dd = th.copy(); dd[0] = 0; dd[2] = 0
                est['e2'] = G2 + H2 @ dd
                ent['e2_trunc_max'] = float(np.abs(avg(d2['trunc_G'], d2['sizes'])).max())
            if os.path.exists(fs):
                d3 = np.load(fs)
                Tm = dict(zip([str(x) for x in d3['names']], avg(d3['T'].T, d3['sizes'])))
                a1, b2, c2 = th[1], th[3], th[4]
                corr = np.zeros(5)
                for row, i in (('p', 0), ('a', 1)):
                    corr[i] = 0.5 * (Tm[f'T_{row}bb'] * b2 * b2 + 2 * Tm[f'T_{row}bc'] * b2 * c2 + Tm[f'T_{row}cc'] * c2 * c2
                                     + 2 * Tm[f'T_{row}ab'] * a1 * b2 + 2 * Tm[f'T_{row}ac'] * a1 * c2)
                ent['T_second'] = {k: float(v) for k, v in Tm.items()}
                est['linp_s'] = pr['linp'] + corr
                if 'e2' in est:
                    est['e2s'] = est['e2'] + corr
            ent['estimates'] = {k: np.asarray(v).tolist() for k, v in est.items()}
            best = [k for k in ('e2s', 'e2', 'linp_s', 'linp') if k in est][0]
            ent['G_best'] = np.asarray(est[best]).tolist(); ent['best'] = best
            if sid in sim:
                m, se = np.array(sim[sid]['mean']), np.array(sim[sid]['se'])
                ent['z'] = {k: np.nan_to_num((np.asarray(v) - m) / np.where(se > 0, se, np.nan)).tolist() for k, v in est.items()}
                ent['relerr'] = {k: (np.abs(np.asarray(v) - m) / np.maximum(np.abs(m), 1e-12)).tolist() for k, v in est.items()}
                sez = np.where(se > 0, se, np.nan)
                ent.update(sim_mean=m.tolist(), sim_se=se.tolist(), sim_N=sim[sid]['N'],
                           z_linp=np.nan_to_num((pr['linp'] - m) / sez).tolist(),
                           z_lin0=np.nan_to_num((pr['lin0'] - m) / sez).tolist(),
                           relerr_linp=(np.abs(pr['linp'] - m) / np.maximum(np.abs(m), 1e-12)).tolist())
            outp[sid] = ent
        json.dump(outp, open(os.path.join(OUT, 'gsmall_points.json'), 'w'), indent=1)
        for sid, e in sorted(outp.items(), key=lambda kv: (kv[1]['alpha'], kv[1]['step'])):
            print(f"{sid:16s} theta {np.round(e['theta'], 3)}")
            if 'sim_mean' in e:
                print(' ' * 4, f"{'sim':7s}", np.array2string(np.array(e['sim_mean']), precision=5),
                      ' se', np.array2string(np.array(e['sim_se']), precision=1))
            for k, v in e['estimates'].items():
                line = ' ' * 4 + f"{k:7s} " + np.array2string(np.array(v), precision=5)
                if 'z' in e:
                    line += '  z ' + np.array2string(np.round(e['z'][k], 1)) + '  rel ' + np.array2string(np.round(e['relerr'][k], 3))
                print(line)
