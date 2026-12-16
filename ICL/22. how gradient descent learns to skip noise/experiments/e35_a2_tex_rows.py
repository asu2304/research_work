"""print the LaTeX rows of the a2 results table (runs/e35_theory/a2/summary_grid.json)"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, '..', 'runs', 'e35_theory', 'a2', 'summary_grid.json')))
for k, r in enumerate(R):
    kind = 'DP' if r['theory_kind'] == 'exact DP' else 'asym'
    line = (f"{r['alpha']} & {r['T']} & ${r['sim']:+.6f}$ & ${r['se']:.1e}$ & ${r['theory']:+.6f}$ & {kind} & "
            f"${r['theory_drawn']:+.6f}$ & ${r['z_drawn']:+.2f}$ & ${r['pinf']:+.6f}$ \\\\")
    if k % 5 == 4:
        line += ' \\hline'
    print(line)
print('chi2_drawn', sum(r['z_drawn'] ** 2 for r in R))
for a in (0.2, 0.4, 0.6, 0.8):
    r = [x for x in R if x['alpha'] == a][0]
    print('alpha', a, 'pinf', r['pinf'], 'kappa', r['kappa'])
