"""E26b -- exact per-query E[vote_i] on the running-example table (alpha=0.7) up to i=400, to check
the proved error law  E[vote_i] = alpha^3 S H_{i-1}/i + O(1/i)  (i * error must stay bounded)."""
import json, os, sys
import numpy as np
from e26_exact_pull_dp import pull_table
T = int(sys.argv[1]) if len(sys.argv) > 1 else 400
succ = ((1, 2), (0, 3), (2, 3), (0, 1)); a = 0.7
pq = pull_table(succ, a, T=T, TS=10, per_query=True)
S = 0.0521 / 0.185   # sum_y C_y/(alpha pi_y + b): C=(1/64,1/96,1/64,1/96), pi uniform
S = (2 * (1 / 64) + 2 * (1 / 96)) / (a / 4 + 0.01)
out = []
for k, v in enumerate(pq):
    i = 10 + k
    H = sum(1 / j for j in range(1, i))
    main = a ** 3 * S * H / i
    out.append(dict(i=i, vote=float(v), main=main, i_times_err=float(i * (v - main))))
json.dump(dict(S=S, rows=out), open(os.path.join(os.path.dirname(__file__), '..', 'runs', f'e26b_error_scaling_T{T}.json'), 'w'), indent=0)
for r in out:
    if r['i'] in (10, 25, 50, 75, 100, 150, 200, 300, 399):
        print(r)
