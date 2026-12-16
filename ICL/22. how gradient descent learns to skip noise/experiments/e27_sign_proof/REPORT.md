# Hand-checkable proof that C_y >= 0 for every table (all 1299 (table, class) cases)

Verified by `python3 verify_all.py` (run from this folder; exact sympy arithmetic, ~20 s, ends with
`ALL ASSERTIONS PASSED`). Every lemma below and the exhaustiveness of the case split are asserted on all cases.

Setting: closed class K (size k), P(v,w)=1/2 on the two successors, pi stationary, Z=(I-P+1 pi^T)^{-1}, D=Z-I,
C_y = sum_{v in K} pi_v^2 P(v,y) D(v,y).
Notation: A = pred(y) = {v in K : y in succ(v)}, p = P(.,y) = (1/2) 1_A, u = D(.,y), v' = the successor of v
other than y. Then **C_y = (1/2) sum_{v in A} pi_v^2 u_v**.

## Lemmas (any k)
- **L1** (Poisson equation): (I-P)u = p - pi_y 1, pi^T u = 0. (Also for periodic chains.)
- **L2**: pi_y = (1/2) sum_{v in A} pi_v.
- **L3** (hitting times): m_w = E_w[tau_y] (tau_y = first n>=0 at y), M = sum_w pi_w m_w, T_v = E_v[first n>=1 at y].
  Then T_y = 1/pi_y and **u_v = pi_y (1 + M - T_v)**. For v in A: T_v = 1 + m_{v'}/2.
  Proof: (I-P)m = 1 off y, 1 - T_y at y; pi^T gives T_y = 1/pi_y; so (I-P)(Z e_y + pi_y m) = 0, hence
  Z e_y + pi_y m = Z_yy 1, and pi^T gives Z_yy = pi_y(1+M). Finally u_v = Z(v,y) - delta_vy.
- **L4** (Dirichlet form): E := sum_{v in A} pi_v u_v = sum_{v,w} pi_v P(v,w)(u_v - u_w)^2 >= 0, with E = 0 iff A = K.
  (E = 2<u,(I-P)u>_pi; only pi^T P = pi^T is used, not reversibility.)
- **L5** (Abel summation): order A by non-increasing pi, S_j = prefix sums of pi_v u_v. Then
  2C = sum_j (pi_(j) - pi_(j+1)) S_j + pi_min E. So all S_j >= 0 and A != K  =>  C > 0.
  For A = {a,b} with pi_a >= pi_b it suffices that u_a >= 0.

## Case split (exhaustive for k <= 4)
| case | condition | (table,class,y) triples | proof |
|---|---|---|---|
| F0 | A = K | 792 | L4: u = 0, C = 0 (the equality case) |
| F2 | \|A\| = 1, or y in A and \|A\| = 2 | 1992 | pi constant on A (L2), C = (c/2) E > 0 |
| F3 | y not in A, A = K \ {y} | 468 | m_w = 2, pi_y = 1/3, M = 4/3, T = 2 < 7/3: u > 0 on A |
| R1 | k = 4, y not in A, \|A\| = 2 | 684 | by hand, 3 sub-cases (below) |
| R2 | k = 4, y in A, \|A\| = 3 | 396 | 18-row table of exact rationals (r2_table.txt) |

### R1 (K = {y,a,b,d}, A = {a,b}); 1 = 3 pi_y + pi_d, so pi_y <= 1/3; by L5 enough: u >= 0 at the larger-pi predecessor
- R1.i (a', b' in {a,b}): m_a = m_b = 2, m_d >= 3, so M - 1 >= pi_y + 2 pi_d > 0: u_a, u_b > 0.
- R1.ii (a' = b' = d): m_d = 2(m_a - 1), pi_d >= pi_y; u_a >= 0 iff (m_a-1)(1-2pi_d) <= 2 pi_y m_a; true since 1 - 2pi_d = 3pi_y - pi_d <= 2pi_y.
- R1.iii (exactly one predecessor x feeds d, the other is z): the 3x3 hitting system has six solutions (m_x,m_z,m_d):
  succ(d)={x,z}: (8/3,2,10/3) [z'=z], (14/5,12/5,18/5) [z'=x]; succ(d)={x,d}: (4,2,6), (4,3,6); succ(d)={z,d}: (3,2,4), (10/3,8/3,14/3).
  So m_z <= m_x <= m_d, 2 <= m_z <= 3. (I) u_z >= 0: M >= (1-pi_y) m_z >= (2/3) m_z >= m_z - 1.
  (II) u_x >= 0 when pi_x >= pi_z: u_x >= 0 iff (m_x-1)(3pi_y - pi_d - pi_x) <= pi_x + pi_z m_z; with pi_x = pi_y + t,
  pi_z = pi_y - t the right side is >= 3pi_y - t; d self-loop: pi_d >= pi_x, m_x <= 4, left <= max(0, 3(pi_y - 2t));
  otherwise pi_d >= pi_x/2, m_x - 1 <= 9/5, left <= 2.7(pi_y - t). Both <= 3pi_y - t.

### R2 (K = {y,b,c,d}, A = {y,b,c}); pi_y = pi_b + pi_c is the largest in A
Configurations (y', b', c', succ d): 33 irreducible, 18 orbits under b<->c. Table in `r2_table.txt` (pi, m, M, u, C per row;
each row: solve 4 stationary + 3 hitting equations by hand). Every row C_y > 0. Closing reasons:
- "all u >= 0": L5.
- "Abel": u_y >= 0 and pi_y u_y + pi_b u_b >= 0, so prefix sums >= 0, L5.
- "gamma" (rows 10, 12, 14: y' = d, b',c' in {b,c}, succ d = {b,c}): m = (2,2,3), pi_y = 2/5, pi_d = 1/5, M = 7/5,
  u_y = -1/25, u_b = u_c = 4/25; since pi_b^2 + pi_c^2 >= pi_y^2/2, 2C >= pi_y^2/25 > 0.

## Equality
Every case except F0 gives C > 0; F0 gives C = 0. So C_y = 0 iff y in succ(v) for every v in K.

## Open (for a case-free proof)
Pointwise u >= 0 on A fails in 216 triples; Abel prefix sums fail only in R2.gamma. Conjecture holding in all 3876 instances:
"v in A \ {y} and pi_v >= pi_y => u_v >= 0". L1-L5, F0, F2, F3 hold for any k; only R1, R2 use k = 4.

(Proof found by a sub-agent on 2026-12-13, independently re-run and verified.)
