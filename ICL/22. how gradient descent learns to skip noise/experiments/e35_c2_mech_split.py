import sys, os, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e35_c2_mech_classes import NTRANS, UNIF, NCLS
f = sys.argv[1]; col = int(sys.argv[2]) if len(sys.argv) > 2 else 1
d = np.load(f); v, ti = d['v'][:, col], d['ti']
T = int(f.split('_T')[1].split('_')[0])
def p(name, m):
    print(f'{name:28s} n={m.sum():7d}  mean {v[m].mean():+.4e} ({v[m].std()/math.sqrt(m.sum()):.1e})  T*={T*v[m].mean():+.4f}  share {v[m].sum()/v.sum():+.3f}')
p('all', np.ones_like(ti, bool))
for k in range(4): p(f'ntrans={k}', NTRANS[ti] == k)
p('no transient, uniform pi', (NTRANS[ti] == 0) & UNIF[ti])
p('no transient, nonuniform', (NTRANS[ti] == 0) & ~UNIF[ti])
p('two classes', NCLS[ti] == 2)
