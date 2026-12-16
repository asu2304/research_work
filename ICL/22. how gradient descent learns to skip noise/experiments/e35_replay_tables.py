"""Replay the RNG of every e35_pulls_sim run to recover which table each simulated sequence used
(generate() draws the table indices first in every batch). Saves runs/e35_pulls_sim/tables_<file>.npy.
Used to compare simulation with the theory averaged over the SAME tables (removes table-sampling noise)."""
import os, sys, glob, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import generate, TABLES
D = os.path.join(HERE, '..', 'runs', 'e35_pulls_sim')
for f in sorted(glob.glob(os.path.join(D, 'sim_*.json'))):
    out = f.replace('sim_', 'tables_').replace('.json', '.npy')
    if os.path.exists(out):
        continue
    r = json.load(open(f)); rng = np.random.default_rng(10_000 + r['seed']); idx = []; done = 0
    while done < r['N']:
        n = min(2000, r['N'] - done)
        st = rng.bit_generator.state
        idx.append(rng.integers(0, len(TABLES), n))
        rng.bit_generator.state = st
        if done + n < r['N']:
            generate(n, r['T'], r['alpha'], rng)                  # advance the stream exactly as the run did
        done += n
    np.save(out, np.concatenate(idx)); print(os.path.basename(out), flush=True)
