"""ablation of the key-0 convention: h_0 = 0 instead of e_{x_0}; prediction: E[U_N] goes from
(1-alpha) alpha^2 (|pi|^2 - 1/4)/i  to  (1-alpha) alpha^2 |pi|^2 / i  (pure self-exclusion)."""
import os, sys, math, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e35_c2_mech_decomp as Dm
from e34_formula_vs_simulation import generate, TABLES
from e35_c2_mech_theory import exact_all
_oh = torch.nn.functional.one_hot
class F:  # patched one_hot used only for h_0
    @staticmethod
    def one_hot(x, n): return torch.zeros(len(x), n, dtype=torch.long)
torch.set_num_threads(4)
alpha, T, N = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
ex = exact_all(); Epp = np.array([float(sum(a * pp for a, _, pp in p)) for p in ex])
for tag in ('h0=e_x0', 'h0=0'):
    if tag == 'h0=0': torch.nn.functional.one_hot = F.one_hot
    rng = np.random.default_rng(5); ti = rng.integers(0, len(TABLES), N)
    v = Dm.decomp_per_sequence(generate(N, T, alpha, rng, tables=TABLES[ti]), ti, alpha)
    hm = np.mean([T / i for i in range(T // 2, T)]); pp = Epp[ti].mean()
    th = hm * (1 - alpha) * alpha ** 2 * (pp - (0.25 if tag == 'h0=e_x0' else 0))
    print(f'{tag}: T*E[U_N] = {v[:,6].mean()*T:+.5f} ({v[:,6].std()*T/math.sqrt(N):.5f})   asymptotic theory {th:+.5f}', flush=True)
torch.nn.functional.one_hot = _oh
