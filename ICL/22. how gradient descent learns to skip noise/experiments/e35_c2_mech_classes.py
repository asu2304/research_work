"""table classification helpers for c2_mech: n_trans = #transient states, nclass, uniform pi, etc."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES, recurrent_classes
from e35_c2_mech_tables import class_stats

def table_info():
    info = []
    for t in TABLES:
        cl = recurrent_classes(t); rec = sorted(set(sum([list(c) for c in cl], [])))
        cs = class_stats(t)
        unif = all(np.allclose(pi, pi[0]) for _, _, pi, *_ in cs)
        info.append(dict(ntrans=4 - len(rec), ncls=len(cl), size=max(len(c) for c in cl), unif=unif))
    return info
INFO = table_info()
NTRANS = np.array([d['ntrans'] for d in INFO]); UNIF = np.array([d['unif'] for d in INFO]); NCLS = np.array([d['ncls'] for d in INFO])
