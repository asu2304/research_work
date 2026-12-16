"""E35-a2 -- brute-force check of the exact DP: enumerate ALL token sequences of length T+1 (with probabilities)
for one table at small T, compute the a2 vote with e35_a2_c2_pull.pulls_per_sequence, compare with e35_a2_exact."""
import os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e34_formula_vs_simulation import TABLES
from e35_a2_c2_pull import pulls_per_sequence
import e35_a2_exact as E

def enumerate_seqs(succ, alpha, T):
    seqs = np.zeros((1, 0), np.int64); st = np.array([-1]); pr = np.array([1.0])
    for t in range(T + 1):
        S2, st2, pr2 = [], [], []
        for tok in range(8):
            if tok >= 4:
                p = np.full(len(st), (1 - alpha) / 4); ns = st
            else:
                p = np.where(st < 0, alpha / 4, 0.0)
                for s in range(4):
                    p = np.where((st == s) & np.isin(tok, succ[s]), alpha / 2, p)
                ns = np.full(len(st), tok)
            keep = p > 0
            S2.append(np.c_[seqs[keep], np.full(keep.sum(), tok)]); st2.append(ns[keep]); pr2.append(pr[keep] * p[keep])
        seqs, st, pr = np.concatenate(S2), np.concatenate(st2), np.concatenate(pr2)
    return seqs, pr

if __name__ == '__main__':
    T, TS = int(sys.argv[1]), int(sys.argv[2])
    for ti in (0, 7, 500, 1295):
        for alpha in (0.3, 0.75):
            succ = TABLES[ti]
            x, pr = enumerate_seqs(succ, alpha, T)
            v = pulls_per_sequence(x, alpha, TS=TS)[:, 0]
            brute = float((v * pr).sum())
            P = E.Pmat(succ)
            ex = E.noise_part(alpha, T, TS)[0] - E.signal_part(P[None], alpha, T, TS)[0]
            print(f'table {ti:4d} alpha {alpha}: #seq {len(pr)} sum p {pr.sum():.12f}  brute {brute:+.15f}  DP {ex:+.15f}  diff {brute-ex:+.2e}')
