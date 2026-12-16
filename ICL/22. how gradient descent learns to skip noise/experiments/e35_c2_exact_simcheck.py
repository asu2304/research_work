"""E35 c2_exact -- independent simulation of the table-averaged c2 pull at long T (checks the moment DP).
usage: python e35_c2_exact_simcheck.py alpha T N batch seed"""
import sys, os, math, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import generate
from e35_a2_c2_pull import pulls_per_sequence
torch.set_num_threads(int(os.environ.get('NT', '4')))
alpha, T, N, batch, seed = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
rng = np.random.default_rng(seed); vals = []; t0 = time.time()
while len(vals) < N:
    vals += pulls_per_sequence(generate(batch, T, alpha, rng), alpha)[:, 2].tolist()
    v = np.array(vals)
    print(f'alpha {alpha} T {T} N {len(v)}: P_c {v.mean():+.4e} ({v.std(ddof=1)/math.sqrt(len(v)):.1e})  [{time.time()-t0:.0f}s]', flush=True)
out = os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_exact', f'sim_a{alpha}_T{T}_s{seed}.json')
json.dump(dict(alpha=alpha, T=T, N=len(v), mean=float(v.mean()), se=float(v.std(ddof=1) / math.sqrt(len(v)))), open(out, 'w'))
