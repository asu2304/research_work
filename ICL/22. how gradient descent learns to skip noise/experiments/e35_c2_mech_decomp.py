"""
E35 c2_mech -- EXACT decomposition of the Rao-Blackwellised c2 vote into named mechanisms.

vote_i = U_Y/(f_Y+b_Y),  U_y = sum_{s in S} f_s X_i(s,y),  sum_y U_y = 0 (exact)
E[vote_i] = E[ sum_y (q_y/(f_y+b_y) - 1) U_y ]          (tower + sum_y U_y = 0; exact)
split y by role at query i (C = closed class containing the current state s_i; tau = other signal tokens):
  T_tau   = sum_{y in tau} (q_y/(f_y+b)-1) U_y        forgotten (transient) tokens      [-> -sum_tau U_y]
  T_Nb    = -(1-gN) sum_{y in N} U_y                  noise, bias weight                 gN = alpha/(alpha+1+4b)
  T_Nf    = sum_{y in N} (q_y/(f_y+bN) - gN) U_y      noise, weight fluctuation
  T_Cb    = -sum_{y in C} b/(f_y+b) U_y               class tokens, b_sig remainder
  T_Cf    = sum_{y in C} (q_y - f_y)/(f_y+b) U_y      class tokens, recency/frequency fluctuation
Also: UN = sum_{y in N} U_y, Utau = sum_{y in tau} U_y, ntau_seen = #tau tokens among keys, pp = <f,hbar>_S.
"""
import os, sys, math, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import generate, bias, TABLES, recurrent_classes
NAMES = ['RB', 'T_tau', 'T_Nb', 'T_Nf', 'T_Cb', 'T_Cf', 'UN', 'Utau', 'ntau_over_i', 'pp']

def class_mask():
    """CM[table, s, s'] = 1 if s recurrent and s' in the closed class of s"""
    CM = np.zeros((len(TABLES), 4, 4), bool)
    for t, succ in enumerate(TABLES):
        for c in recurrent_classes(succ):
            for s in c:
                CM[t, s, list(c)] = True
    return CM
CM = torch.as_tensor(class_mask())

def decomp_per_sequence(x, ti, alpha, TS=None):
    N, T1 = x.shape; T = T1 - 1
    TS = T // 2 if TS is None else TS
    xt = torch.as_tensor(x); tb = torch.as_tensor(TABLES[ti])
    b = torch.as_tensor(bias(alpha), dtype=torch.float64); bS, bN = float(b[0]), float(b[4])
    gN = (1 - alpha) / 4 / ((1 - alpha) / 4 + bN) if alpha < 1 else 1.0
    ar = torch.arange(N)
    P = torch.zeros(N, 4, 4, dtype=torch.float64)
    for k in range(2):
        P[ar[:, None], torch.arange(4)[None, :], tb[:, :, k]] += 0.5
    cm = CM[torch.as_tensor(ti)]                                   # (N,4,4)
    cnt = torch.zeros(N, 8, dtype=torch.float64); Mm = torch.zeros(N, 8, 8, dtype=torch.float64)
    Bv = torch.zeros(N, 8, dtype=torch.float64); tot = torch.zeros(N, len(NAMES), dtype=torch.float64)
    state = torch.full((N,), -1, dtype=torch.long)
    for t in range(T):
        tok = xt[:, t]; state = torch.where(tok < 4, tok, state)
        if t >= TS:
            f = cnt / t
            X = (Mm[:, :, :4] - f[:, :, None] * Bv[:, None, :4]) / t
            U = (X * f[:, None, :4]).sum(2)
            q = torch.empty(N, 8, dtype=torch.float64); q[:, 4:] = (1 - alpha) / 4
            st = state.clamp(min=0); has = (state >= 0)
            q[:, :4] = alpha * torch.where(has[:, None], P[ar, st], torch.full((N, 4), .25, dtype=torch.float64))
            inC = cm[ar, st] & has[:, None]                         # (N,4) class of current state
            r = q / (f + b) - 1
            US = U[:, :4]
            Ttau = torch.where(~inC, r[:, :4] * US, torch.zeros_like(US)).sum(1)
            UN = U[:, 4:].sum(1)
            TNb = -(1 - gN) * UN
            TNf = ((q[:, 4:] / (f[:, 4:] + bN) - gN) * U[:, 4:]).sum(1)
            TCb = torch.where(inC, -bS / (f[:, :4] + bS) * US, torch.zeros_like(US)).sum(1)
            TCf = torch.where(inC, (q[:, :4] - f[:, :4]) / (f[:, :4] + bS) * US, torch.zeros_like(US)).sum(1)
            Utau = torch.where(~inC, US, torch.zeros_like(US)).sum(1)
            ntau = torch.where(~inC, f[:, :4], torch.zeros_like(US)).sum(1)
            pp = (f[:, :4] * Bv[:, :4] / t).sum(1)
            RB = (q / (f + b) * U).sum(1)
            tot += torch.stack([RB, Ttau, TNb, TNf, TCb, TCf, UN, Utau, ntau, pp], 1)
        h = torch.nn.functional.one_hot(xt[:, 0], 8).double() if t == 0 else cnt / t
        Mm[ar, xt[:, t]] += h; Bv += h; cnt[ar, xt[:, t]] += 1
    return (tot / (T - TS)).numpy()

def run(alpha, T, N, seed, batch=5000):
    rng = np.random.default_rng(seed); out, tis = [], []
    done = 0
    while done < N:
        n = min(batch, N - done); ti = rng.integers(0, len(TABLES), n)
        x = generate(n, T, alpha, rng, tables=TABLES[ti])
        out.append(decomp_per_sequence(x, ti, alpha)); tis.append(ti); done += n
    return np.concatenate(out), np.concatenate(tis)

if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('NT', '6')))
    alpha, T, N, seed = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    t0 = time.time(); v, ti = run(alpha, T, N, seed)
    OUT = os.path.join(HERE, '..', 'runs', 'e35_theory', 'c2_mech', 'sim'); os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f'decomp_a{alpha}_T{T}_s{seed}.npz'), v=v, ti=ti)
    m, se = v.mean(0), v.std(0) / math.sqrt(len(v))
    print(f'alpha={alpha} T={T} N={N} {time.time()-t0:.0f}s   (T* = T x mean; theory c-terms are T* / (2 ln 2))')
    for n_, a, s in zip(NAMES, m, se):
        print(f'  {n_:12s} {a:+.4e} ({s:.1e})   T*={a*T:+.5f} ({s*T:.5f})')
    print('  check sum of T_ terms - RB:', (v[:, 1:6].sum(1) - v[:, 0]).std())
