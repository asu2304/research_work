"""print the LaTeX rows of the c2 results table (runs/e35_theory/c2_summary_grid.json)"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_summary_grid.json')))
kind = {'exact DP': 'exact', 'moment DP': 'moment', 'fit of moment DP': 'fit'}
def sci(x):
    m, e = f'{x:.3e}'.split('e'); return f'${m}\\times10^{{{int(e)}}}$'
for k, r in enumerate(R):
    line = (f"{r['alpha']} & {r['T']} & {sci(r['sim'])} & {sci(r['se'])} & {sci(r['theory'])} & {kind[r['theory_kind']]} & "
            f"{sci(r['theory_drawn'])} & ${r['z_drawn']:+.2f}$ & {sci(r['closed_form'])} & {r['T']*r['sim']:.4f} \\\\")
    if k % 5 == 4: line += ' \\hline'
    print(line)
print(sum(r['z_drawn'] ** 2 for r in R), max(abs(r['z_drawn']) for r in R))
