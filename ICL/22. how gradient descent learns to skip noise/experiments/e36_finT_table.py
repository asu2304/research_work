"""E36 finT: theory-vs-simulation tables from runs/e36_field/finT/gT_points.json (+ 1/T extrapolation of the tsweep).
Writes runs/e36_field/finT/table_T100.md, table_tsweep.md and prints them."""
import json, os
import numpy as np
F22 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
FD = os.path.join(F22, 'runs', 'e36_field')
N = ('p', 'a1', 'a2', 'b2', 'c2')


def fmt(x):
    return f'{x:+.3e}'


def main():
    R = json.load(open(os.path.join(FD, 'finT', 'gT_points.json')))
    S = json.load(open(os.path.join(FD, 'sim', 'results.json')))
    P = json.load(open(os.path.join(FD, 'sim', 'test_points.json')))
    lines = ['| id | alpha | step | comp | sim (s.e.) | G_T theory | z | rel | G_inf | z_inf | dMEAN | dFLUCT |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    summ = []
    for g in ('traj', 'random'):
        for pt in P[g]:
            r = R.get(pt['id'])
            if not r or r.get('version') != 'v2':
                continue
            s = S[pt['id']]
            for k in range(5):
                m, se = s['mean'][k], s['se'][k]
                if se == 0 and m == 0:
                    continue
                th = r['G_T'][k]
                z = (th - m) / se if se > 0 else float('nan')
                rel = (th - m) / abs(m) if m != 0 else float('nan')
                gi = r['G_inf'][k] if r['G_inf'] else float('nan')
                zi = (gi - m) / se if se > 0 else float('nan')
                dm = r['d_mean'][k] if r['d_mean'] else float('nan')
                lines.append(f"| {pt['id']} | {pt['alpha']} | {pt.get('step', '-')} | {N[k]} | {fmt(m)} ({se:.1e}) | {fmt(th)} | "
                             f"{z:+.1f} | {rel:+.3f} | {fmt(gi)} | {zi:+.1f} | {fmt(dm)} | {fmt(r['d_fluct'][k])} |")
                summ.append((pt['id'], N[k], z, rel, zi, abs(m) / se if se > 0 else np.inf))
            lines.append(f"| {pt['id']} | | | loss | {s['loss']:.5f} ({s['loss_se']:.0e}) | {r['loss_T']:.5f} | "
                         f"{(r['loss_T']-s['loss'])/s['loss_se']:+.1f} | | | | | |")
    md = '\n'.join(lines)
    # summary statistics: median |rel| over components that are significant (|sim|/se > 10)
    sig = [x for x in summ if x[5] > 10]
    out = [f'points with v2 results: {len({x[0] for x in summ})};  significant components: {len(sig)}']
    for k in N:
        rk = [abs(x[3]) for x in sig if x[1] == k]
        ri = [abs(x[4] / x[5]) for x in sig if x[1] == k]     # relative error of G_inf
        if rk:
            out.append(f'  {k:3s}: median |rel err| G_T {np.median(rk):.3f}  (90%: {np.quantile(rk, .9):.3f});  '
                       f'G_inf median |rel err| {np.median(ri):.3f}   n={len(rk)}')
    open(os.path.join(FD, 'finT', 'table_T100.md'), 'w').write(md + '\n\n' + '\n'.join(out) + '\n')
    print(md); print('\n'.join(out))
    # tsweep
    tl = ['| alpha | step | T | comp | sim (s.e.) | G_T theory | z | rel | G_inf | source |', '|---|---|---|---|---|---|---|---|---|---|']
    for pt in P['tsweep']:
        s = S.get(pt['id']); r = R.get(pt['id'])
        base = R.get(f"tsweep_a{pt['alpha']}_s{pt['step']}_T400")
        src = 'computed'
        if r is None and base is not None and base.get('G_inf'):
            # 1/T extrapolation from T=400: G_T ~ G_inf + c/T
            Ginf = np.array(base['G_inf']); c = (np.array(base['G_T']) - Ginf) * 400
            r = dict(G_T=(Ginf + c / pt['T']).tolist(), G_inf=base['G_inf']); src = 'extrap 1/T from T=400'
        if r is None or s is None:
            continue
        for k in range(5):
            m, se = s['mean'][k], s['se'][k]
            th = r['G_T'][k]
            tl.append(f"| {pt['alpha']} | {pt['step']} | {pt['T']} | {N[k]} | {fmt(m)} ({se:.0e}) | {fmt(th)} | "
                      f"{(th-m)/max(se,1e-300):+.1f} | {(th-m)/max(abs(m),1e-300):+.3f} | "
                      f"{fmt(r['G_inf'][k]) if r.get('G_inf') else '-'} | {src} |")
    open(os.path.join(FD, 'finT', 'table_tsweep.md'), 'w').write('\n'.join(tl) + '\n')
    print('\n'.join(tl))


if __name__ == '__main__':
    main()
