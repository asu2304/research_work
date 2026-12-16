"""
E35 c2_exact -- O(T) "k-moment DP" for the c2 pull at large T, and the mechanism decomposition.

Same affine running statistics as e35_c2_exact_dp.py (1, c[s], B[s], M[s], Q2, A1, A2), but instead of resolving the
count k of the target y we carry its MOMENTS:  m[p, stat, z] = E[k^p * stat * 1[state = z]],  p = 0..P.
A token a != y keeps k, a token a = y maps k -> k+1, i.e. layer p receives sum_q C(p,q) (updated layer q). Exact.

Everything that is polynomial in the tokens is then EXACT at any T. Only w = 1/(f+b) is not polynomial; we expand it
around a class-conditional centre (delta method) and keep n <= P-1 orders. The truncation is checked against the
exact k-resolved DP (e35_c2_exact_dp.py) at T <= 1000 and its size is reported (the n = P-1 term).

Classes: c(z) = recurrent class of the current signal state z; z = none or transient -> bucket 0.
Class-conditional centres at query i (all exact expectations):
    P(c), fbar_c = E[f | c], hbar_c = E[h_i | c], mu_c = P(x_{i+1} = y | c), wbar_c = 1/(fbar_c + b[y]).
Exact decomposition of E[1[x_{i+1}=y] w_i H_i], H_i = sum_s h_i[s] X_i(s,y), X = (1/i)sum_j (1[x_j=y]-f) h_j:
    A   = sum_c mu_c wbar_c sum_s hbar_c[s] E[X_s 1[c]]                     unconditional key covariance
          = A_hit (hit x label, centred at fbar_c)  +  A_PB (- f x mean label: -Cov(f, mean label | c))
    L   = sum_z wbar_c (P2(z,y) - mu_c) sum_s hbar_c[s] E[X_s 1[z]]          target <-> key-covariance correlation
    Hf  = sum_z wbar_c P2(z,y) E[sum_s (h_i[s] - hbar_c[s]) X_s 1[z]]       query-histogram fluctuation
    Wf_n= sum_z (-1)^n wbar_c^{n+1} P2(z,y) E[(f - fbar_c)^n H 1[z]]         weight fluctuation, order n >= 1
Diagnostic (unconditional, global centres): E[X_s] = PieceA + start + PieceB with
    PieceA = (1/i) sum_j Cov(1[x_j=y], h_j[s]),  start = (1/i) sum_j (mu_j - fbar) E h_j[s],  PieceB = -Cov(f, B_s)/i.
"""
import math, os, sys, time, json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e34_formula_vs_simulation import bias, TABLES, recurrent_classes
from e35_c2_exact_dp import shapes, Pmat, ONE, C0, B0, M0, Q2, A1, A2, NST, OUT

DT = torch.float64
NAMES = ['A_hit', 'A_PB', 'L', 'Hf', 'Wf1', 'Wf2', 'Wf3', 'Wf4', 'gPA', 'gstart', 'gPB', 'mass']


def class_map(tab):
    """(5,) class index per z: 0 = none/transient, 1.. = recurrent class"""
    cm = np.zeros(5, int)
    for ci, c in enumerate(recurrent_classes(tab)):
        for s in c:
            cm[s + 1] = ci + 1
    return cm


def moment_dp(tables, alphas, Tmax, P=int(os.environ.get("PMOM", "5")), rec_every=1):
    """alphas: list; batch = (alpha, table, y). Returns arrays (n_alpha, n, 5, n_rec)."""
    alphas = list(np.atleast_1d(alphas)); na = len(alphas); n = len(tables); Bt = na * n * 5
    yv = np.tile(np.arange(5), na * n)
    al_np = np.repeat(np.array(alphas, float), n * 5)
    al = torch.as_tensor(al_np, dtype=DT)
    Ps = np.stack([Pmat(t) for t in tables])
    Pext = np.zeros((n, 5, 4)); Pext[:, 0, :] = 0.25; Pext[:, 1:, :] = Ps
    psig = torch.as_tensor(al_np[:, None, None] * np.tile(np.repeat(Pext, 5, axis=0), (na, 1, 1)), dtype=DT)
    P2 = np.zeros((Bt, 5)); Cz = np.zeros((Bt, 5, 3)); by = np.zeros(Bt)
    cms = [class_map(t) for t in tables]
    for b in range(Bt):
        ia, rem = divmod(b, n * 5); tb, y = divmod(rem, 5); alpha = alphas[ia]
        P2[b] = (alpha * (1 - alpha) * Pext[tb][:, y] + alpha ** 2 * (Pext[tb] @ Ps[tb])[:, y]) if y < 4 \
            else (1 - alpha) / 4
        Cz[b, np.arange(5), cms[tb]] = 1
        by[b] = bias(alpha)[min(y, 4)]
    P2 = torch.as_tensor(P2, dtype=DT); Cz = torch.as_tensor(Cz, dtype=DT); by = torch.as_tensor(by, dtype=DT)
    mult = torch.as_tensor(np.where(yv < 4, 1.0, 4.0), dtype=DT)
    isn = torch.as_tensor((yv == 4).astype(float), dtype=DT)
    isy_sig = [torch.as_tensor((yv == a).astype(float), dtype=DT) for a in range(4)]
    Bin = torch.as_tensor(np.array([[math.comb(p, q) for q in range(P + 1)] for p in range(P + 1)]), dtype=DT)
    pn = (1 - al) / 4

    def shift(U):                       # layer p <- sum_q C(p,q) U[q]   (k -> k+1)
        return torch.einsum('pq,q...->p...', Bin, U)

    m = torch.zeros(P + 1, NST, Bt, 5, dtype=DT)
    pw = torch.arange(P + 1, dtype=DT)
    # ---- t = 0 (from state none): k = 1[x_0 = y]; layer p holds k^p * stat
    for a in range(4):
        isy = isy_sig[a]; p_ = al / 4; z = a + 1
        kp = isy[None, :] * torch.ones(P + 1, 1, dtype=DT); kp[0] = 1.0       # k^p with k = isy (0^0 = 1)
        for st in (ONE, C0 + a, B0 + a, Q2, A2):
            m[:, st, :, z] += p_ * kp
        m[:, M0 + a, :, z] += p_ * kp * isy
        m[:, A1, :, z] += p_ * kp * isy
    m[0, ONE, :, 0] += 4 * pn
    m[1:, ONE, :, 0] += pn * isn                      # k = 1 when x_0 is the noise target
    # deterministic history for the global Piece-A diagnostic
    mu0 = torch.where(torch.as_tensor(yv < 4), al / 4, pn)
    R = (mu0 * al / 4)[None, :].repeat(4, 1)        # sum_j mu_j E h_j[s]   (4,Bt)
    ts = list(range(1, Tmax, rec_every))
    res = {k: np.zeros((na, n, 5, len(ts))) for k in NAMES}
    res['i'] = np.array(ts)
    col = 0
    for t in range(1, Tmax):
        i = float(t)
        # ======== query i = t
        if (t - 1) % rec_every == 0:
            E1 = m[0, ONE]                                            # (Bt,5)
            Pc = torch.einsum('bz,bzc->bc', E1, Cz)
            safe = torch.where(Pc > 0, Pc, torch.ones_like(Pc))
            fbar_c = torch.einsum('bz,bzc->bc', m[1, ONE], Cz) / (i * safe)
            hbar_c = torch.einsum('sbz,bzc->sbc', m[0, C0:C0 + 4], Cz) / (i * safe)
            mu_c = torch.einsum('bz,bzc->bc', P2 * E1, Cz) / safe
            fbar = torch.einsum('bc,bzc->bz', fbar_c, Cz)              # back to z
            hbar = torch.einsum('sbc,bzc->sbz', hbar_c, Cz)
            mu = torch.einsum('bc,bzc->bz', mu_c, Cz)
            wbar = 1.0 / (fbar + by[:, None])
            EM = m[0, M0:M0 + 4]; EfB = m[1, B0:B0 + 4] / i; EB = m[0, B0:B0 + 4]
            EX = (EM - EfB) / i                                       # E[X_s 1[z]]  (4,Bt,5)
            HbX = (hbar * EX).sum(0)
            HbX_PB = (hbar * (-(EfB - fbar[None] * EB) / i)).sum(0)
            def EkH(q):                                               # E[k^q H 1[z]]
                return (m[q, A1] - m[q + 1, A2] / i) / i ** 2
            H0 = EkH(0)
            A_all = (mu * wbar * HbX).sum(1)
            A_PB = (mu * wbar * HbX_PB).sum(1)
            out = {'A_hit': A_all - A_PB, 'A_PB': A_PB,
                   'L': (wbar * (P2 - mu) * HbX).sum(1),
                   'Hf': (wbar * P2 * (H0 - HbX)).sum(1)}
            EkHs = [EkH(q) for q in range(P)]
            for nn in range(1, min(P, 5)):
                Ed = sum(math.comb(nn, q) * (-fbar) ** (nn - q) * i ** (-q) * EkHs[q] for q in range(nn + 1))
                out[f'Wf{nn}'] = ((-1) ** nn * wbar ** (nn + 1) * P2 * Ed).sum(1)
            # global diagnostic split of E[X]
            mass = E1.sum(1)
            gf = m[1, ONE].sum(1) / i
            gh = m[0, C0:C0 + 4].sum(2) / i                            # (4,Bt)
            gmu = (P2 * E1).sum(1)
            gw = 1.0 / (gf + by)
            gEM, gEB, gEfB = EM.sum(2), EB.sum(2), EfB.sum(2)
            pref = gmu * gw
            out['gPA'] = pref * (gh * (gEM - R) / i).sum(0)
            out['gstart'] = pref * (gh * (R - gf * gEB) / i).sum(0)
            out['gPB'] = pref * (gh * (-(gEfB - gf * gEB)) / i).sum(0)
            out['mass'] = mass
            for k, v in out.items():
                res[k][..., col] = (v * (mult if k != 'mass' else 1)).reshape(na, n, 5).numpy()
            col += 1
        if t == Tmax - 1:
            break
        # ======== emit x_t
        # history for Piece A: mu_t = P(x_t = y), E h_t = E c_t / t
        Eh_t = m[0, C0:C0 + 4].sum(2) / i
        mu_t = torch.where(torch.as_tensor(yv < 4), (m[0, ONE][:, :, None] * psig).sum(1)[torch.arange(Bt), np.minimum(yv, 3)],
                           pn)
        R = R + mu_t[None] * Eh_t
        c = m[:, C0:C0 + 4]; Q = m[:, Q2]
        cq = c / i
        common = m.clone()
        common[:, B0:B0 + 4] += cq
        common[:, A2] += Q / i
        new = (pn * (4 - isn))[None, None, :, None] * common
        ynoise = common.clone()
        ynoise[:, M0:M0 + 4] += cq
        ynoise[:, A1] += Q / i
        new += (pn * isn)[None, None, :, None] * shift(ynoise)
        for a in range(4):
            Ea = (psig[None, None, :, :, a] * m).sum(3)               # (P+1,NST,Bt)
            isy = isy_sig[a][None, :]
            ca = Ea[:, C0 + a]
            U = Ea.clone()
            cqa = Ea[:, C0:C0 + 4] / i
            U[:, A1] = Ea[:, A1] + isy * (Ea[:, Q2] + ca) / i + Ea[:, M0 + a]
            U[:, A2] = Ea[:, A2] + (Ea[:, Q2] + ca) / i + Ea[:, B0 + a]
            U[:, Q2] = Ea[:, Q2] + 2 * ca + Ea[:, ONE]
            U[:, M0:M0 + 4] = Ea[:, M0:M0 + 4] + isy[:, None] * cqa
            U[:, B0:B0 + 4] = Ea[:, B0:B0 + 4] + cqa
            U[:, C0 + a] = ca + Ea[:, ONE]
            new[..., a + 1] += (1 - isy) * U + isy * shift(U)
        m = new
    return res


def total(res, upto=4):
    return sum(res[k] for k in ['A_hit', 'A_PB', 'L', 'Hf'] + [f'Wf{n}' for n in range(1, upto + 1)])


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(int(os.environ.get('NT', '8')))
    mode = sys.argv[1]
    if mode == 'run':
        Tmax, every = int(sys.argv[2]), int(sys.argv[3])
        alphas = [0.2, 0.4, 0.6, 0.8, 1.0]
        reps, counts, ids = shapes()
        t0 = time.time()
        r = moment_dp(reps, alphas, Tmax, rec_every=every)
        np.savez_compressed(os.path.join(OUT, f'mom_T{Tmax}_e{every}.npz'), reps=reps, counts=counts,
                            alphas=np.array(alphas), **r)
        print(f'Tmax {Tmax} every {every} done in {time.time()-t0:.0f}s', flush=True)
