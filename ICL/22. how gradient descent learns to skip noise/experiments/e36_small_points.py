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
            if sid in sim:
                m, se = np.array(sim[sid]['mean']), np.array(sim[sid]['se'])
                sez = np.where(se > 0, se, np.nan)
                ent.update(sim_mean=m.tolist(), sim_se=se.tolist(), sim_N=sim[sid]['N'],
                           z_linp=np.nan_to_num((pr['linp'] - m) / sez).tolist(),
                           z_lin0=np.nan_to_num((pr['lin0'] - m) / sez).tolist(),
                           relerr_linp=(np.abs(pr['linp'] - m) / np.maximum(np.abs(m), 1e-12)).tolist())
            outp[sid] = ent
        json.dump(outp, open(os.path.join(OUT, 'gsmall_points.json'), 'w'), indent=1)
        for sid, e in sorted(outp.items(), key=lambda kv: (kv[1]['alpha'], kv[1]['step'])):
            print(f"{sid:16s}", 'linp', np.array2string(np.array(e['G_linp']), precision=5, suppress_small=False))
            if 'sim_mean' in e:
                print(' ' * 16, 'sim ', np.array2string(np.array(e['sim_mean']), precision=5),
                      ' se', np.array2string(np.array(e['sim_se']), precision=1))
                print(' ' * 16, 'z_linp', np.round(e['z_linp'], 1), ' z_lin0', np.round(e['z_lin0'], 1))
