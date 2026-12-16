"""E35 c2_expand -- table: simulated T*P_c vs exact mean-field and the asymptotic formula."""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_expand')
ex = json.load(open(os.path.join(D, 'exactMF_vs_asym.json')))
print('| alpha | T | N | T*P_c sim (raw, RB target) | T*E[vote-cv] sim | exact MF + E[vote-cv] | exact MF | asymptote |')
print('|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(os.path.join(D, 'sim_a*_s7.json')), key=lambda f: (json.load(open(f))['alpha'], json.load(open(f))['T'])):
    r = json.load(open(f)); k = f"{r['alpha']}_{r['T']}"
    e = ex[k]
    print(f"| {r['alpha']} | {r['T']} | {r['N']} | {r['actRB'][0]:+.4f} ({r['actRB'][1]:.4f}) | {r['diff'][0]:+.5f} ({r['diff'][1]:.5f}) |"
          f" {e['exactMF'] + r['diff'][0]:.4f} ({r['diff'][1]:.4f}) | {e['exactMF']:.4f} | {e['asym']:.4f} |")
