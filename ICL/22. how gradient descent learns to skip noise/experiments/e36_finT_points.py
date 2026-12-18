"""
E36 finT -- production driver: G_T at every shared test point, with the breakdown
    G_T = G_inf  +  dMEAN  +  dFLUCT
      G_inf  : T -> inf limit (agents limA / limB; read from their files)
      M1     : finite-T FIRST-MOMENT model (exact conditional means of the key sums given the query configuration,
               ratio of means) -- carries the finite-i bias: start-up, transient states, near-query keys, window
      dMEAN  = M1 - G_inf        (corrections (b)+(c)+(d) + limit-machinery differences)
      dFLUCT = G_T - M1          (correction (a): fluctuation of the key sums -- unseen successors, finite counts)
Per point: runs/e36_field/finT/points/<id>.npz (per orbit, per position).  Summary: runs/e36_field/finT/gT_points.json
usage: python e36_finT_points.py GROUP [ids...]      GROUP in traj, random, tsweep
tsweep: one run to T=Tsweep_max (per-position g(i) does not depend on T), windows [T/2,T) cut from it.
"""
import fcntl, glob, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e36_finT_core as C   # noqa: E402
import e36_finT_core2 as C2   # noqa: E402

F22 = os.path.abspath(os.path.join(HERE, '..'))
FD = os.path.join(F22, 'runs', 'e36_field')
OUT = os.path.join(FD, 'finT')
os.makedirs(os.path.join(OUT, 'points'), exist_ok=True)
OPTS = dict(h=1.0, K=10, A=16, qweight=0.5, gcut=1e-7)
TSWEEP_MAX = int(os.environ.get('FINT_TSWEEP_MAX', '400'))


def load_ginf():
    G = {}
    for f in sorted(glob.glob(os.path.join(FD, 'limA', 'ginf_points_part*.json'))):
        for k, v in json.load(open(f)).items():
            if 'G' in v:
                G.setdefault(k, {})['limA'] = dict(G=v['G'], err=v.get('err'), L=v.get('L'))
    for f in [os.path.join(FD, 'limB', 'ginf_points.json')]:
        if os.path.exists(f):
            for k, v in json.load(open(f)).items():
                if 'G' in v:
                    G.setdefault(k, {})['limB'] = dict(G=v['G'], L=v.get('L'), method=v.get('method'))
    return G


def table_avg(res, counts, key, lo, hi):
    idx = sorted(res); w = counts[idx] / counts[idx].sum()
    return sum(wi * np.asarray(res[o][key][lo:hi]).mean(0) for wi, o in zip(w, idx))


def save_summary(pid, rec):
    fn = os.path.join(OUT, 'gT_points.json')
    with open(fn + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        R = json.load(open(fn)) if os.path.exists(fn) else {}
        R[pid] = rec
        json.dump(R, open(fn + '.tmp', 'w'), indent=1)
        os.replace(fn + '.tmp', fn)


def run_point(pt, Ts, ginf, sim):
    theta, alpha = pt['theta'], pt['alpha']
    Tmax = max(Ts)
    o = dict(OPTS, ilo=min(Ts) // 2)
    t0 = time.time()
    res, counts = C2.gT2(theta, alpha, Tmax, dict(o, mode='both'))
    res1 = {k: dict(g=v['g_M1'], loss=v['loss_M1']) for k, v in res.items()}
    t1 = t2 = time.time()
    np.savez(os.path.join(OUT, 'points', f"{pt['id']}.npz"),
             orbits=np.array(sorted(res)), counts=counts,
             g=np.stack([res[k]['g'] for k in sorted(res)]), loss=np.stack([res[k]['loss'] for k in sorted(res)]),
             g_M1=np.stack([res1[k]['g'] for k in sorted(res1)]),
             loss_M1=np.stack([res1[k]['loss'] for k in sorted(res1)]), theta=theta, alpha=alpha, opts=json.dumps(o))
    out = {}
    for T in Ts:
        pid = pt['id'] if len(Ts) == 1 else pt['id'].rsplit('_T', 1)[0] + f'_T{T}'
        g = table_avg(res, counts, 'g', T // 2, T); L = float(table_avg(res, counts, 'loss', T // 2, T))
        g1 = table_avg(res1, counts, 'g', T // 2, T); L1 = float(table_avg(res1, counts, 'loss', T // 2, T))
        base = pt['id'] if len(Ts) == 1 else 'traj_a{}_s{}'.format(pt['alpha'], pt['step'])
        gi = ginf.get(pid) or ginf.get(base) or {}
        src = 'limA' if 'limA' in gi else ('limB' if 'limB' in gi else None)
        Ginf = np.array(gi[src]['G']) if src else None
        rec = dict(id=pid, alpha=alpha, T=T, theta=theta, G_T=g.tolist(), loss_T=L, G_M1=g1.tolist(), loss_M1=L1,
                   G_inf=None if Ginf is None else Ginf.tolist(), G_inf_source=src,
                   G_inf_both={k: v['G'] for k, v in gi.items()},
                   d_mean=None if Ginf is None else (g1 - Ginf).tolist(), d_fluct=(g - g1).tolist(),
                   seconds=dict(gT=t1 - t0, M1=t2 - t1), opts=o, status='numerical, v2 chain (sp,s,D); approximations see REPORT', version='v2')
        s = sim.get(pid)
        if s:
            m, se = np.array(s['mean']), np.maximum(np.array(s['se']), 1e-300)
            rec.update(sim=s['mean'], sim_se=s['se'], sim_loss=s['loss'], z=((g - m) / se).tolist(),
                       rel=((g - m) / np.maximum(np.abs(m), 1e-300)).tolist(), z_loss=(L - s['loss']) / s['loss_se'])
            if Ginf is not None:
                rec['z_inf'] = ((Ginf - m) / se).tolist()
        save_summary(pid, rec)
        out[pid] = rec
        print(pid, f'gT {t1-t0:.0f}s M1 {t2-t1:.0f}s', ' '.join(f'{v:+.3e}' for v in g),
              ('z ' + ' '.join(f'{v:+.1f}' for v in rec['z'])) if s else '', flush=True)
    return out


if __name__ == '__main__':
    os.environ.setdefault('TMPDIR', os.path.expanduser('~/.cache/ashu_tmp'))
    group = sys.argv[1]; ids = sys.argv[2:]
    P = json.load(open(os.path.join(FD, 'sim', 'test_points.json')))
    sim = json.load(open(os.path.join(FD, 'sim', 'results.json')))
    ginf = load_ginf()
    done = json.load(open(os.path.join(OUT, 'gT_points.json'))) if os.path.exists(os.path.join(OUT, 'gT_points.json')) else {}
    if group == 'tsweep':
        seen = set()
        for pt in P['tsweep']:
            key = (pt['alpha'], pt['step'])
            if key in seen or (ids and pt['id'] not in ids):
                continue
            seen.add(key)
            Ts = sorted({q['T'] for q in P['tsweep'] if (q['alpha'], q['step']) == key and q['T'] <= TSWEEP_MAX})
            run_point(dict(pt, id=pt['id']), Ts, ginf, sim)
    else:
        for pt in P[group]:
            if ids and pt['id'] not in ids:
                continue
            if pt['id'] in done and done[pt['id']].get('version') == 'v2':
                continue
            run_point(pt, [pt['T']], ginf, sim)
