# Why the induction weight $b_2$ rises at the first step of training — complete, self-contained explanation

This file is written so that **any reader (human or AI) with no access to the code or the slides** can follow
the whole argument from zero to the final theorem. Every symbol is defined before it is used, every
approximation is named, and every step is checked on one concrete running example with real numbers.

The matching slide deck is `1. b2_pull.tex` / `1. b2_pull.pdf` in the same folder (86 slides). Slide numbers are
quoted below as "(slide N)" only for cross-reference; the file does not depend on them.

---

## 0. Note to the AI reading this

The person you are talking to (Ashutosh, MS student) wants to understand this proof well enough to explain it to
their advisor. Their explicit preferences, learned the hard way:

1. **Go slowly. Be easy.** Explain one idea at a time.
2. **Never abstract things away.** If a step "follows from" something, write out *what* and *why*, even if it is
   long. Number of lines does not matter.
3. **Always use the running example's concrete numbers** (Section 2.4) to show each step on real values.
4. **No unexplained jargon.** E.g. "leading order", "stationary", "mixing", "fundamental matrix" must be explained in
   plain words the first time (this file does so in Section 14, "Glossary").
5. **Write formulas in full** — e.g. write $P_b$ as the explicit average over sequences and over the 50 query
   positions, not as a symbol.
6. **Precise, clear-cut answers.** If they ask "what exactly is this covariance?", answer with: over *what* the
   average is taken, *which* quantities are random, and a number.
7. **Be honest about status.** Say clearly what is proved exactly, what is an approximation, what is cited,
   what is only measured (Section 12 has the table).

---

## 00. The whole project from the very start: what we are doing and why (read this first)

This section gives the context *around* the $b_2$ proof: where the problem comes from, how the model was
reduced to five numbers, and why "$b_2$ rises at step 1" matters. Sections 1–16 then do the proof itself.

### 00.1 The research question in one paragraph
**In-context learning (ICL)** means a model learns a rule *from the text it is reading*, not from its weights.
The classic mechanism in transformers is the **induction head**: "find an earlier place where the current token
appeared, look at what came right after it, and predict that." Prior work (Edelman et al. 2024, arXiv 2402.11004;
Nichani–Damian–Lee 2024, arXiv 2402.14735; Bietti et al. 2023, "Birth of a Transformer") studies this on clean
Markov chains, where the token that decides the next one is always **directly before** it.
**Our twist:** the Markov sequence is interrupted by random **noise tokens**, so the token that decides the next
one (the "state") can sit **any number of positions back**. A plain "previous-token" head now fails; the model
must learn to **skip the noise and recover the state**. The question of the project:

> **How does gradient descent, starting from zero weights, build a circuit that skips the noise?**

Working paper title: *How Gradient Descent Builds a Noise-Skipping Induction Head* (target: an ICLR-type venue).

### 00.2 Where the data comes from (the original, large setup)
The project began (folders 1–10 of the repository) with a larger task: vocabulary of 20 tokens (10 signal, 10
noise), sequences of length 200, a full 2-layer attention-only transformer (one-hot token ⊕ one-hot position,
attention width 220, separate $W_q,W_k,W_v,W_o$), trained with cross-entropy on the last 100 positions.
The data generator is the same as in Section 2 below, just bigger:
1. per sequence, draw a fresh random table: each signal state gets **2 equally likely successors**;
2. at each step, with probability $\alpha$ emit a successor of the current state (and move to it); with
   probability $1-\alpha$ emit a uniform noise token (state stays the same).
Because every sequence has its **own** table, nothing can be memorised in the weights: the model must read the
table off the context. Trained models did learn the task, and a hand-built "perfect" construction (layer 1:
recover the last signal token; layer 2: attend to keys whose recovered state equals mine, copy their token)
matched them.

### 00.3 The reduction: from 93,312 numbers to five
To be able to *prove* things about training, the task and the model were shrunk step by step. Each step was
checked to keep gradient descent's behaviour (loss within ~0.003 nats of the construction):
- **Smaller task (folder 14):** $V=8$ (signal 0–3, noise 4–7), $T=100$, loss on positions 50–99. This is the
  task used in this file.
- **No output softmax / unembedding:** the value/output maps are frozen to the identity ($W_{ov}=I$), so layer 2's
  output is already a probability distribution over tokens; a fixed **readout bias** adds the probability for
  noise tokens (Section 3.3). Without the bias the model is *forbidden* from filtering noise (a noise target
  would cost ~69 nats), so the bias is needed.
- **Folder 18:** only the entries of $W_{qk}$ that the construction uses are left trainable: 10,060 of 93,312.
  Gradient descent (Adam, zero init) still matches the construction.
- **Folder 19:** entries that should be equal by symmetry (relabelling tokens) are tied → **five numbers**
  $(p,a_1,a_2,b_2,c_2)$ (Section 3.4). `src/five.py` re-implements this model directly in five scalars and
  reproduces folder 19's loss to $10^{-7}$ and gradients to $10^{-6}$.

What the five numbers do (all start at 0):
- $p$ (recency) and $a_1$ (layer-1 noise veto) together make layer 1 **skip noise and recover the state**;
- $b_2$ = the **induction** weight in layer 2 ("attend to keys whose recovered state equals my token");
- $c_2$ = the state weight ("keys whose recovered state equals *my* recovered state"; works after noise too);
- $a_2$ = layer-2 noise veto (stop copying noise tokens).

### 00.4 The full story of training (the context of this proof)
The project's main theorem (`proofs/7_complete_theorem.pdf`) describes training of the five numbers from zero
under Adam, in stages:
1. **Gating (exact):** at $\theta=0$, layer 1's numbers $p,a_1$ have **exactly zero gradient**, because layer 1's
   output only enters layer 2 multiplied by $b_2$ or $c_2$, which are 0. So **layer 2 must move first.**
2. **Step 1 (this file):** $a_2$ goes down, $b_2$ and $c_2$ go **up**. Because Adam's first step moves each
   number by $\pm$lr according to the **sign** of its gradient, "does $b_2$ go up?" is exactly "is the pull
   $P_b>0$?".
3. **Skip seed:** once $b_2>0$, layer 1 receives gradient for the first time. Its first direction is
   recency + noise veto, and the veto's size is $\approx(1-\alpha)\times$(the induction pull). So **$b_2$ is what
   teaches layer 1 to skip noise.**
4. Later stages: $c_2$ settles at a balance value $c_2^*=b_2/2+\tfrac12\log\frac{1-\alpha}{\alpha}+0.514$, the veto keeps
   strengthening at every step, and $b_2$ settles (dense noise) or drifts slowly (sparse noise).

### 00.5 Why the $b_2$ result matters
- It is the **first link of the whole chain**: if $b_2$ did not rise at step 1, layer 1 would stay gated
  (zero gradient) through the induction channel, and the noise-skipping circuit would have no seed.
- It shows that **from exactly zero, the loss surface already points at the induction construction.** Gradient
  descent does not wander and stumble on it.
- Why it is not obvious: at $\theta=0$ the model is a pure **unigram** counter (it predicts token frequencies of
  the context). The table is fresh in every sequence, so the plain bigram "token $v$ is usually followed by $y$"
  carries **no** information when averaged over tables. Any push towards induction must come from **order**
  correlations inside one sequence ("a $v$, then later a $y$"), and noise tokens dilute and delay those
  correlations by an unbounded random number of positions. The proof shows that the noise **cancels exactly**
  from the total correlation (Lemma 2), and what remains is $\ge 0$ for every one of the 1296 tables (Lemma 4),
  $>0$ for every informative one.
- **Scope, stated honestly:** this is a lemma about the **first step** of the **five-number** model, at zero
  initialisation, with $V=8$. It is a building block of the paper's dynamics theorem, not the whole paper.

### 00.6 What exactly is proved (preview of Section 12)
- For every table and every $\alpha\in(0,1]$: $P_b = 2\ln2\,\frac{\ln T}{T}\,\alpha^3 S + O(1/T)$ with $S\ge0$, $S>0$
  exactly for the 1083 informative tables (of 1296).
- At the actual $T=100$: the pull **averaged over tables** is $>0$ for **every** $\alpha\in(0,1]$ (computer-assisted
  certificate); every informative table is $>0$ for every $\alpha\in[0.05,1]$; the pull is $>0$ on all 19 real
  training sets. Exceptions are stated exactly (uninformative tables trapped in a 2-state class can be
  slightly negative, never below $-2.3\times10^{-6}$).
- Not yet done for a paper: the computer-assisted certificates use floating point with a $10^{-9}$ rounding
  allowance, not interval arithmetic.

---

## 1. The big picture in five sentences

1. A two-layer attention model is trained to predict the next token of a sequence produced by a random Markov
   chain that is interrupted by random "noise" tokens.
2. The model has only **five numbers** $(p, a_1, a_2, b_2, c_2)$, all starting at $0$. The number $b_2$ is the
   **induction** weight: "attend to positions whose *previous* token equals my current token".
3. With the Adam optimiser, the very first step moves every number by $\pm\text{lr}$ according to the **sign** of
   its gradient. So "does $b_2$ go up at step 1?" is exactly "is $P_b := -\partial L/\partial b_2$ at $\theta=0$
   positive?" We call $P_b$ the **pull** on $b_2$.
4. We show
   $$P_b \;\approx\; 2\ln 2\cdot\frac{\ln T}{T}\cdot\alpha^3\cdot\sum_{y}\frac{C_y}{\alpha\pi_y+b_{\rm sig}},
   \qquad C_y=\sum_v \pi_v^2\,P(v,y)\,D(v,y)\;\ge\;0 \text{ for every table.}$$
5. The argument uses **four lemmas**:
   - **Lemma 1 — Covariance law** (exact): the gradient of one prediction is a weight times a covariance over keys.
   - **Lemma 2 — Lag lemma** (exact): the total "a $v$, then a $y$ later" covariance, summed over all gaps, equals
     $\alpha\pi_v D(v,y)$; the noise cancels out of the total.
   - **Lemma 3 — Mixing lemma** (standard, cited): the chain forgets its past geometrically fast; this justifies
     every "$\approx$".
   - **Lemma 4 — Sign lemma** ($C_y\ge0$): proved by hand for every table (Section 11.4; uniform $\pi$ in 11.2), and cross-checked by an
     exact finite computer check (exact fractions).

---

## 2. The data

### 2.1 Tokens
- Vocabulary of $8$ tokens. **Signal** tokens $S=\{0,1,2,3\}$, **noise** tokens $N=\{4,5,6,7\}$.

### 2.2 How one sequence is generated
**Step 1: draw a random table.** Each signal token $s$ gets exactly **two different successors** $\mathrm{succ}(s)\subset S$,
chosen at random. There are $\binom42=6$ choices per state, so $6^4=1296$ possible tables. Each successor has
probability $\tfrac12$:
$$P(s,v)=\tfrac12\,\mathbf 1[v\in\mathrm{succ}(s)].$$
$P$ is a $4\times4$ matrix (the "table"), each row has two entries $\tfrac12$.

**Step 2: emit tokens one at a time.** Keep a **state** = the last signal token emitted. At each step:
- with probability $\alpha$: emit a successor of the current state (each successor w.p. $\alpha/2$); it becomes the new state;
- with probability $1-\alpha$: emit a uniformly random noise token (each w.p. $(1-\alpha)/4$); **the state does not change**.

The noise decision is made **without looking at anything** (coin flip first, then a uniform noise token). This fact is used later (Section 7.5).

Every sequence draws **its own table**, so the model cannot memorise successors; it must read them from context
("what came after a 0 earlier in this sequence?"). That is in-context learning.

- Sequence length $T=100$ (positions $0..99$). $\alpha$ = signal density (studied values $0.2..1.0$).

### 2.3 The prediction task and loss
- At position $t$ the model reads $x_0,\dots,x_t$ and outputs a distribution $q_t$ over the 8 tokens.
- **Target** $y_t = x_{t+1}$. Loss at $t$: $\ell_t=-\log q_t[y_t]$.
- **Scored window** $W=\{50,\dots,99\}$ (the second half: long context). Total loss
  $$L=\mathbb E_{\text{seq}}\Big[\frac1{50}\sum_{t=50}^{99}\ell_t\Big],$$
  where $\mathbb E_{\text{seq}}$ = average over sequences (draw a table uniformly from the 1296, then generate 100+1 tokens).
- Best possible predictor (knows table and state): $\alpha/2$ on each successor of the state, $(1-\alpha)/4$ on each noise token.

### 2.4 The running example (used everywhere below)
Table:

| state $s$ | $\mathrm{succ}(s)$ |
|---|---|
| 0 | {1, 2} |
| 1 | {0, 3} |
| 2 | {2, 3} |
| 3 | {0, 1} |

Every state has exactly two predecessors (0 ← 1,3; 1 ← 0,3; 2 ← 0,2; 3 ← 1,2), so in the long run each state is
equally common: $\pi=(\tfrac14,\tfrac14,\tfrac14,\tfrac14)$. $\alpha=0.7$.

A short sequence (gray = noise):

| position $t$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | (10) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| token $x_t$ | 1 | *5* | 3 | 0 | *6* | *4* | 2 | 2 | *7* | 3 | 0 |
| state after $t$ | 1 | 1 | 3 | 0 | 0 | 0 | 2 | 2 | 2 | 3 | 0 |

At $t=6$ the token 2 is a successor of state 0, even though two noise tokens sit between them. ($x_{10}=0$ is assumed, so that query 9 has a target.)

---

## 3. The model

### 3.1 One attention layer = a weighted average of earlier tokens
For a query at position $i$, each earlier key $j$ gets a score $s_{ij}$; weights are a softmax
$A_{ij}=e^{s_{ij}}/\sum_k e^{s_{ik}}$; the output is $\mathrm{out}_i=\sum_j A_{ij}e_{x_j}$ ($e_v$ = one-hot of $v$).
So the output is itself a distribution over tokens: $\mathrm{out}_i[v]=\sum_{j:x_j=v}A_{ij}$.

Two facts used constantly:
1. **All scores equal ⇒ uniform weights**; then the output is the **histogram** of the earlier tokens.
2. **Only score differences matter**; raising one key's score takes weight from all others.

### 3.2 Mask (important detail)
**Strictly causal**: query $i$ sees keys $j<i$ only — a position does **not** attend to itself — *except position 0*,
which attends to itself (otherwise its softmax would be empty). Code: `src/five.py`,
`torch.triu(full(-inf), diagonal=0)` then `m[0,0]=0`. This is the mask in folders 18, 19, 21, 22.
So query $i\ge1$ has exactly $i$ keys: $j=0,\dots,i-1$.

### 3.3 The two layers
- **Layer 1** ("what came before me?"): position $j$ averages tokens $k<j$:
  $r_j=\sum_{k<j}A^{(1)}_{jk}e_{x_k}$. Ideal: $r_j=e_v$ with $v$ = last *signal* token before $j$ — the
  "label" of key $j$ says "I came after state $v$" (skipping any noise).
- **Layer 2** ("who came after my state?"): query $i$ averages key tokens $j<i$:
  $f_i=\sum_{j<i}A^{(2)}_{ij}e_{x_j}$. Ideal: attend to keys whose label equals the query's state; they hold
  its successors, so $f_i\approx\tfrac12$ on each successor.
- **Readout**: $q_i=(f_i+b)/(1+\mathbf 1^\top b)$, a fixed bias $b$: $b[y]=b_{\rm sig}=0.01$ on signal tokens,
  $b_{\rm noise}=(1-\alpha)(1+4b_{\rm sig})/(4\alpha)$ on noise tokens (0.1114 at $\alpha=0.7$).
  It gives noise tokens their probability. No unembedding, no softmax at the output: $f_i$ is already a
  distribution (sums to 1), so the denominator $1+\mathbf 1^\top b$ is a **constant**.
- Value/output maps are fixed to identity ($W_{ov}=I$).

### 3.4 The five numbers
Notation: $\nu_j=\mathbf 1[x_j\text{ is noise}]$, $\sigma_i=1-\nu_i$, $\langle r_i,r_j\rangle_S=\sum_{s\in S}r_i[s]r_j[s]$.
$$\text{layer 1: } s^{(1)}_{jk}=-p\,(j-k)+a_1\nu_k,\qquad
\text{layer 2: } s^{(2)}_{ij}=a_2\nu_j+b_2\,\sigma_i\,r_j[x_i]+c_2\langle r_i,r_j\rangle_S .$$

| number | boosts | ideal |
|---|---|---|
| $p$ | layer 1: recent keys | $>0$ |
| $a_1$ | layer 1: noise keys (veto if $<0$) | $\ll0$ |
| $a_2$ | layer 2: noise keys (veto) | $\ll0$ |
| $b_2$ | layer 2: keys whose label = **my token** (only if my token is signal) — **induction** | $>0$ |
| $c_2$ | layer 2: keys whose label = **my label** (works at noise queries too) | $>0$ |

Example: query 9 (token 3): $b_2$ boosts key 3, whose label is 3 and which holds $0\in\mathrm{succ}(3)$ — correct.

### 3.5 At initialisation ($\theta=0$)
All five numbers are 0, so all scores are 0 and all attention is uniform:
- layer 1: $r_j=h_j$ := **histogram** of $x_0..x_{j-1}$, i.e. $h_j[v]=\frac1j\sum_{k<j}\mathbf 1[x_k=v]$ (for $j\ge1$);
  $h_0=e_{x_0}$ (position 0 sees itself);
- layer 2: $A^{(2)}_{ij}=1/i$ for every key $j<i$; hence $f_i[y]=\frac1i\sum_{j<i}\mathbf 1[x_j=y]$ = share of $y$ among the keys.

---

## 4. Why only the sign of the gradient matters (the first step)

Adam's first update: after bias correction $\hat m=g$, $\hat v=g^2$, so the step is
$-\mathrm{lr}\cdot g/(|g|+\epsilon)$: its **direction** is always $-\mathrm{sign}(g)$ (exact); its size is $\approx\mathrm{lr}$ once $|g|\gg\epsilon=10^{-8}$ (on all our training sets $|g|\ge1675\,\epsilon$). (In the code the raw parameter is the logit
times $\sqrt{108}$ and Adam has lr 1.0, so in logit units every number moves by $1/\sqrt{108}=0.096$.)

Measured step 1 (every $\alpha<1$): $p=0,\ a_1=0,\ a_2=-0.096,\ b_2=+0.096,\ c_2=+0.096$.
($p,a_1$ have exactly zero gradient at $\theta=0$: layer 1's output enters layer 2 only through the $b_2$ and $c_2$
terms, both multiplied by 0.)

Define the **pull** $P_b := -\partial L/\partial b_2\,|_{\theta=0}$. $b_2$ goes up at step 1 **iff $P_b>0$**, however
small. Measured at $T=100$:

| $\alpha$ | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|
| $P_b\ (10^{-3})$ | 0.18 | 1.09 | 3.01 | 6.20 | 10.28 |

**The whole question: why is $P_b>0$ for every $\alpha$ and every table?**

---

## 5. Lemma 1 — the covariance law (exact)

### 5.1 Intuition on three keys
Keys hold $2, 5, 3$; right answer $y=3$; all scores 0 so weights $(\tfrac13,\tfrac13,\tfrac13)$, $f[3]=\tfrac13$.
A number $\kappa$ adds $\kappa\phi_j$ to key $j$'s score, where the **feature** $\phi_j$ is fixed by the data
(for $b_2$: "how much key $j$ came after my token"). Raise $\kappa$ to 0.3:
- if $\phi=(0,0,1)$ (the feature is on the key holding the answer): weights $(.30,.30,.40)$, $f[3]=0.40$, loss falls 1.10 → 0.91;
- if $\phi=(1,0,0)$ (feature on a wrong key): $f[3]=0.30$, loss rises to 1.21.

Rule: GD raises $\kappa$ iff the $\phi=1$ keys hold the right answer **more often than the average key** — a covariance.

### 5.2 Exact derivation
One query, keys $j$ with weights $A_j$, target $y$, $\partial s_j/\partial\kappa=\phi_j$, $\bar\phi=\sum_jA_j\phi_j$.
1. Softmax derivative: $\partial A_k/\partial\kappa=A_k(\phi_k-\bar\phi)$.
2. $f[y]=\sum_kA_k\mathbf 1[x_k=y]$, so
   $\partial f[y]/\partial\kappa=\sum_kA_k\mathbf 1[x_k=y](\phi_k-\bar\phi)=\mathrm{Cov}_{j\sim A}(\mathbf 1[x_j=y],\phi_j)$.
3. $\ell=-\log\frac{f[y]+b[y]}{1+\mathbf 1^\top b}$ with constant denominator, so
   $\partial\ell/\partial\kappa=-w\,\partial f[y]/\partial\kappa$, $w=1/(f[y]+b[y])>0$.

$$\boxed{-\frac{\partial\ell}{\partial\kappa}=w\cdot\mathrm{Cov}_{j\sim A}\big(\mathbf 1[x_j=y],\,\phi_j\big)}$$
$w>0$ sets the size, never the sign. Check (example A): Cov $=\tfrac13-\tfrac13\cdot\tfrac13=+\tfrac29=0.222$; measured slope $(0.40-0.33)/0.3=0.23$. ✓

### 5.3 Applied to $b_2$ at $\theta=0$: one query's "vote"
At $\theta=0$: $\phi_{ij}=\sigma_i h_j[x_i]$ (share of key $j$'s past that is my token; 0 if my token is noise), and
$A_{ij}=1/i$. Write $v=x_i$ (query token), $y=x_{i+1}$ (target). Then
$$\text{vote}_i:=-\frac{\partial\ell_i}{\partial b_2}=w_i\,\sigma_i\,X_i,\qquad
X_i=\frac1i\sum_{j<i}\mathbf 1[x_j=y]\,h_j[v]\;-\;f_i[y]\cdot\frac1i\sum_{j<i}h_j[v],\qquad w_i=\frac1{f_i[y]+b[y]}.$$

**This covariance (call it the "row covariance") is over the keys $j$ of ONE sequence**, with weights $1/i$. It is
a random number: it changes from sequence to sequence.

**Example, query 9** ($v=3$, $y=0$):

| key $j$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| $x_j$ | 1 | 5 | 3 | 0 | 6 | 4 | 2 | 2 | 7 |
| $\mathbf 1[x_j=0]$ | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 | 0 |
| $h_j[3]$ | 0 | 0 | 0 | 1/3 | 1/4 | 1/5 | 1/6 | 1/7 | 1/8 |

- average of (hit × h) $=\tfrac19\cdot\tfrac13=0.0370$; average hit $=f_9[0]=\tfrac19$; average $h=\tfrac19(\tfrac13+\dots+\tfrac18)=0.1353$
- $X_9=0.0370-0.111\times0.1353=+0.0220$; $w_9=1/(0.111+0.01)=8.26$; **vote$_9=+0.182$** (finite-difference check 0.182 ✓).

Why positive: key 3 (right after the earlier 3) has the most "3" in its past *and* holds the answer 0.

---

## 6. The pull written out in full

The derivative of an average is the average of derivatives, so
$$P_b=\mathbb E_{\text{seq}}\Bigg[\frac1{50}\sum_{i=50}^{99}\frac{\sigma_i}{f_i[x_{i+1}]+b[x_{i+1}]}
\Big(\frac1i\sum_{j<i}\mathbf 1[x_j=x_{i+1}]\,h_j[x_i]-f_i[x_{i+1}]\cdot\frac1i\sum_{j<i}h_j[x_i]\Big)\Bigg].$$
Only tokens appear — no parameters, no softmax. Three nested averages: over keys $j<i$ (inside), over the 50 queries,
over sequences (table, then tokens). Noise queries contribute exactly 0.

Why we cannot just compute it: inside, tokens are **multiplied** ($\mathbf 1[x_j=y]\cdot h_j[v]$) and they are
dependent ("a 0 is more likely right after a 3"), so $\mathbb E[ab]\ne\mathbb E[a]\mathbb E[b]$. That dependence is
exactly the effect we want. Strategy: fix one query $i$ and one pair $(v,y)$, compute the average bracket from the
table alone, then add everything back with probabilities.

---

## 7. From keys to lags — the exact rewrites and the two named approximations

### 7.1 Step 1 (exact): the bracket as one sum over keys
For any lists $a_j,b_j$ with uniform weights $1/i$:
$\mathrm{Cov}_j(a,b)=\frac1i\sum_ja_jb_j-\bar a\bar b=\frac1i\sum_j(a_j-\bar a)b_j$ (since $\bar a$ is one number it goes
inside the sum). With $a_j=\mathbf 1[x_j=y]$, $\bar a=f_i[y]$ (because layer 2 is uniform), $b_j=h_j[v]$:
$$X_i=\frac1i\sum_{j<i}\big(\mathbf 1[x_j=y]-f_i[y]\big)\,h_j[v].$$
Query 9: key 3 gives $\tfrac89\cdot\tfrac13=0.2963$; keys 4–8 give $-\tfrac19(0.8845)=-0.0983$; $X_9=\tfrac19(0.1980)=0.0220$ ✓.
Reading: a key holding $y$ pushes up by $h_j[v]$; every other key pushes down a little.

### 7.2 A second kind of average: over sequences
$\mathbb E[\cdot]$ and $\mathrm{Cov}(\cdot,\cdot)$ **without subscript = average / covariance over sequences** (same table,
many generated sequences). Example ($\alpha=0.7$, $i=75$, $v=3$, $y=0$): $X_{75}$ in five sequences:
.0043, −.0032, .0034, .0059, .0010; average over all sequences (exact, no sampling) $\mathbb E[X_{75}]=+0.00225$. (Model convention: key 0 sees itself, $h_0=e_{x_0}$.)

Useful identity: $\mathrm{Cov}(a,b)=\mathbb E[(a-\mathbb E a)\,b]$ ("subtract its own average, multiply, average").

**The two covariances — be precise (the user asked about this):**
- **Row covariance** (Lemma 1): over the keys $j$ *of one sequence*, weights $1/i$. Random (depends on the sequence).
  Example: query 9's $X_9=0.0220$.
- **Column covariance**: fix one key *position* $j$ (and fixed labels $v,y$); take $\mathrm{Cov}(\mathbf 1[x_j=y],\,h_j[v])$
  **over many sequences**. This is one fixed number determined by the table and $\alpha$. Example: key $j=10$, $(v,y)=(3,0)$:
  simulated 0.0043, formula 0.0044.
- Step 2 below turns the average of the row covariance into an average (over keys) of column covariances.

### 7.3 Step 2: replace the random $f_i[y]$ by its long-run value — "Piece A − Piece B"
Average step 1 over sequences: $\mathbb E[X_i]=\frac1i\sum_j\mathbb E[(\mathbf 1[x_j=y]-f_i[y])h_j[v]]$. If $f_i[y]$ were
the fixed number $\mathbb E\mathbf 1[x_j=y]$, each term would be exactly a column covariance. It is not fixed, but stays
close to one number. **Split (a definition, exact):** $f_i[y]=\mu_y+\delta_i$, where
- $\mu_y=\alpha\pi_y$ = frequency of $y$ at any position (signal w.p. $\alpha$, then state $y$ w.p. $\pi_y$). Our table: $\mu_0=0.175$ (simulated 0.1749).
- $\delta_i$ = this sequence's deviation; $\mathbb E\delta_i=0$; typical size $\approx0.26/\sqrt i$ (.083 at $i=10$, .024 at $i=99$).

Plugging in (exact algebra, $\delta_i$ is the same for all keys so it leaves the sum, $\bar h_i=\frac1i\sum_jh_j[v]$):
$$\mathbb E[X_i]=\underbrace{\frac1i\sum_{j<i}\mathrm{Cov}\big(\mathbf 1[x_j=y],h_j[v]\big)}_{\text{Piece A}}\;-\;\underbrace{\mathbb E[\delta_i\,\bar h_i]}_{\text{Piece B}}.$$

Exact (our table, $(3,0)$, no sampling; Piece B := A − E[X], so it also holds the tiny start effect):

| $i$ | Piece A | Piece B | A − B = E[X] |
|---|---|---|---|
| 10 | .00775 | +.00002 | .00773 |
| 25 | .00476 | −.00004 | .00480 |
| 50 | .00300 | −.00003 | .00302 |
| 75 | .00224 | −.00002 | .00225 |
| 99 | .00182 | −.00001 | .00183 |

Piece B < 1% of A (proved O(1/i) in Section 11b): "a few more 0s by luck" says almost nothing about "how many 3s" (correlation −0.02).
Piece B shrinks like $1/i$; Piece A like $(\ln i)/i$. **Approximation #1: drop Piece B.**

> **"Leading order" means only this:** keep the biggest piece, drop pieces that become relatively smaller and smaller
> as the sequence gets longer. Every "$\approx$" in this file is such a drop, and each is justified by the mixing lemma (Section 9).

### 7.4 Grouping by $(v,y)$ — why, and why it is exact
In $X_i$, $v=x_i$ and $y=x_{i+1}$ are themselves **random tokens of the sequence**, and $w_i$ depends on $y$.
To talk about "the covariance of $\mathbf 1[x_j=y]$ and $h_j[v]$" we need $v,y$ to be *fixed labels*. So split by the
query's pair (law of total expectation — exact):
$$\mathbb E_{\text{seq}}[\text{vote}_i]=\sum_{v,y}\Pr(x_i=v,x_{i+1}=y)\cdot\mathbb E[\text{vote}_i\mid x_i=v,x_{i+1}=y],
\qquad \Pr(x_i=v,x_{i+1}=y)=\alpha\pi_v\cdot\alpha P(v,y)\ \text{(signal }v,y).$$
Example $(3,0)$: $0.175\times0.35=0.0613$; simulated 6.19% ✓.

Why not one pooled covariance over everything? Because (a) $w$ differs between groups, and (b) pooling all queries
adds a *between-group* term that is not the effect we want; the final formula is literally a sum over groups.

Order of averaging (answering the user's question): for one query position $i$ — inside each group, average over
sequences key by key (giving column covariances), then average over the keys $j<i$ (the $\frac1i\sum_j$), then weight
the groups by their probabilities and add; finally average over the 50 query positions.

**Approximation #2 (small):** inside a group, conditioning on "$x_i=v,x_{i+1}=y$" changes the statistics only of keys
*near* $i$ (the chain forgets — mixing). We use the unconditional column covariances. Check: key 74 for $i=75$:
conditional 0 vs unconditional .0006; whole mean .00225 vs .00225 (exact).

### 7.5 Which groups matter: only signal $v$ and signal $y$
- $v$ noise ⇒ $\sigma_i=0$ ⇒ vote exactly 0.
- $y$ noise ⇒ the noise decision ignores the past, so $\Pr(x_j=6\mid\text{anything before})=(1-\alpha)/4=0.075$ always
  (simulated .0750 after a 3, .0750 after a 0). Hence every covariance $\mathrm{Cov}(\mathbf 1[x_t=y],\mathbf 1[x_{t-\ell}=v])=0$ ⇒
  Piece A = 0 for every key $j\ge1$ (key 0: Section 11b). (Exact residual given the group: −.000003 vs .00225 for the signal group: an $O(1/i)$ leftover.)
- So only the $4\times4=16$ signal groups remain, and only those with $y\in\mathrm{succ}(v)$ actually occur (8 in our table).

### 7.6 Step 3 (exact): open the label into single earlier positions — where "gaps" come from
$h_j[v]=\frac1j\sum_{k<j}\mathbf 1[x_k=v]$ (example: $h_5[3]=\tfrac15(0+0+1+0+0)$ — five checks, one per earlier position).
Covariance is linear in each argument, so
$$\mathrm{Cov}(\mathbf 1[x_j=y],h_j[v])=\frac1j\sum_{k<j}\mathrm{Cov}(\mathbf 1[x_j=y],\mathbf 1[x_k=v]).$$
Each term involves just **two positions**: a $v$ at $k$ and a $y$ at $j$. Because positions 50–99 are far from the start,
statistics are the same everywhere ("stationary"): the term depends only on the **gap** $\ell=j-k$:
$$c_\ell(v,y):=\mathrm{Cov}\big(\mathbf 1[x_t=y],\mathbf 1[x_{t-\ell}=v]\big).$$
(Simulated gap-1 covariance: .0302 at $j=5$, .0302 at $j=20$, .0303 at $j=60$.) Re-indexing $k=j-\ell$:
$$\mathrm{Cov}(\mathbf 1[x_j=y],h_j[v])=\frac1j\big(c_1+c_2+\dots+c_j\big).$$
**Combined so far:** $\displaystyle\mathbb E X_i\approx\frac1i\sum_{j<i}\frac1j\sum_{\ell=1}^{j}c_\ell(v,y)$:
$\tfrac1i$ = layer 2 averages $i$ keys; $\tfrac1j$ = key $j$'s label averages $j$ past tokens; $c_\ell$ = "does a $y$ follow
a $v$ at gap $\ell$ more often than chance?"

Query 9 check: its only (3 then 0) pair is $x_2=3,x_3=0$: gap 1 at key 3 — exactly the $\tfrac19\cdot\tfrac13$ term.

---

## 8. Lemma 2 — the lag lemma (exact): the noise cancels from the total

**Statement.** For $0<\alpha<1$ and signal $v,y$ in the chain's closed class:
$$\boxed{\sum_{\ell\ge1}c_\ell(v,y)=\alpha\pi_v\cdot D(v,y),\qquad D:=(I-P+\Pi)^{-1}-I\ \ \big(=\textstyle\sum_{n\ge1}(P^n-\Pi)\text{ when this converges}\big)}$$
For the 3 periodic (bipartite) tables $\sum_n(P^n-\Pi)$ does not converge and the regrouping in 8.1(d) is not allowed; the matrix proof (8.2) covers every table.
$D$ depends on the table only — no $\alpha$, no noise. (Closed form: $D=(I-P+\Pi)^{-1}-I$, $\Pi$ = matrix with every row $\pi$.)

### 8.1 Elementary proof
**(a) A $v$ at $t-\ell$; chance of $y$ at $t$.** Right after the $v$ the state is $v$. Each of the $\ell-1$ tokens in between
is signal w.p. $\alpha$ (state moves one table step) or noise (state stays). Position $t$ is $y$ iff it is a signal step
(w.p. $\alpha$) landing on $y$. Only the number $m$ of signal steps in between matters, $m\sim\mathrm{Binomial}(\ell-1,\alpha)$:
$$\Pr(x_t=y\mid x_{t-\ell}=v)=\sum_{m=0}^{\ell-1}\binom{\ell-1}{m}\alpha^m(1-\alpha)^{\ell-1-m}\cdot\alpha P^{m+1}(v,y).$$
By hand on our table, $v=3,y=0$: gap 1: $0.7\times\tfrac12=0.35$. Gap 2: noise in between (0.3): $0.35$; signal (0.7): state
→ 0 or 1, from 0 never to 0, from 1 w.p. ½: $0.7\times\tfrac14=0.175$; total $0.3\cdot0.35+0.7\cdot0.175=0.2275$.
Unconditional chance of a 0: $0.175$.

**(b) To a covariance.** For events $A,B$: $\mathrm{Cov}(\mathbf 1_A,\mathbf 1_B)=\Pr(A)[\Pr(B\mid A)-\Pr(B)]$. With
$\Pr(A)=\alpha\pi_v$, $\Pr(B)=\alpha\pi_y$:
$c_\ell=\alpha\pi_v[\Pr(x_t=y\mid x_{t-\ell}=v)-\alpha\pi_y]$.

| $\ell$ | Pr(0 ∣ 3, ℓ back) | $c_\ell$ formula | $c_\ell$ simulated |
|---|---|---|---|
| 1 | .3500 | .0306 | .0306 |
| 2 | .2275 | .0092 | .0094 |
| 3 | .1907 | .0028 | .0027 |
| 4 | .1797 | .0008 | .0008 |
| 5 | .1764 | .0003 | .0001 |

**(c) Rewrite by table steps.** The binomial probabilities sum to 1, so $\alpha\pi_y$ can be moved inside:
$c_\ell=\alpha\pi_v\cdot\alpha\sum_m\Pr_\ell(m)\,d_{m+1}$ with $d_n:=P^n(v,y)-\pi_y$ = extra chance of landing on $y$ after $n$ table steps.
Our table: $d_1=\tfrac12-\tfrac14=+\tfrac14$, $d_n=0$ for $n\ge2$ (check gap 2: $0.175\cdot0.7\cdot(0.3\cdot\tfrac14)=0.0092$ ✓).

**(d) Add over all gaps and regroup by $n$.**
$\sum_\ell c_\ell=\alpha\pi_v\cdot\alpha\sum_{n\ge1}d_n W_n$, with $W_n:=\sum_\ell\Pr_\ell(m=n-1)$.
By hand at $\alpha=0.7$: $W_1=1+0.3+0.09+\dots=1/0.7=1.4286$; $W_2=0+0.7+0.42+0.189+\dots=1.4286$.

**(e) Why every $W_n=1/\alpha$.** Walk forward from the $v$. $W_n$ counts the positions $t$ at which exactly $n-1$ signal steps
have happened strictly in between — the stretch from just after the $(n-1)$-th signal token up to and including the $n$-th.
Waiting for the next signal token takes on average $1/\alpha$ tokens (geometric waiting time). Noise does not change
*which* table steps happen, it only **stretches** time.

**(f) Result.** $\sum_\ell c_\ell=\alpha\pi_v\cdot\alpha\cdot\frac1\alpha\sum_nd_n=\alpha\pi_vD(v,y)$. The $\alpha$ (last step must be signal)
and the $1/\alpha$ (stretching) cancel exactly.
Check: $D(3,0)=\tfrac14$; $\alpha\pi_3D=0.175\cdot0.25=0.04375$; adding the $c_\ell$: $.0306+.0092+.0028+.0008+.0003+\dots=0.0437$ ✓.

### 8.2 Matrix proof (exact, also covers periodic tables)
One position moves the state by $Q=\alpha P+(1-\alpha)I$. Then $\Pr(x_t=y\mid x_{t-\ell}=v)=\alpha(Q^{\ell-1}P)(v,y)$, and with
$\Pi P=\Pi$: $\sum_\ell c_\ell=\alpha\pi_v\cdot\alpha\big[\sum_{k\ge0}(Q^k-\Pi)P\big](v,y)$. Let $Z=(I-P+\Pi)^{-1}$
(it satisfies $Z\Pi=\Pi Z=\Pi$, $(I-P)Z=I-\Pi$). Since $I-Q=\alpha(I-P)$, one checks $(\alpha(I-P)+\Pi)^{-1}=Z/\alpha+(1-\tfrac1\alpha)\Pi$, so
$\sum_{k\ge0}(Q^k-\Pi)=(Z-\Pi)/\alpha$; and $ZP=Z+\Pi-I$, so $(Z-\Pi)P/\alpha=(Z-I)/\alpha$. Hence
$\sum_\ell c_\ell=\alpha\pi_v(Z-I)(v,y)$, i.e. $D=Z-I$. This needs only $\alpha<1$ ($Q$ aperiodic), not aperiodicity of $P$;
when $P$ is aperiodic $Z-I=\sum_{n\ge1}(P^n-\Pi)$. (Verified numerically on our table and on a periodic table.)

Our table, $D=Z-I$ (rows $v$, columns $y$):
```
v\y    0       1       2       3
0   -0.25   0.0833   0.25  -0.0833
1    0.25  -0.0833  -0.25   0.0833
2   -0.25  -0.25     0.25   0.25
3    0.25   0.25    -0.25  -0.25
```
Note $D$ can be negative (e.g. $D(0,0)=-\tfrac14$: from 0 you never go to 0 next).

---

## 9. Lemma 3 — the mixing lemma (cited, standard)

**Plain meaning: the chain forgets where it started, fast.** Start in state 3, our table, $\alpha=0.7$; distribution after $t$ positions ($Q^t$):

| $t$ | st 0 | st 1 | st 2 | st 3 | farthest from ¼ |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 1 | .7500 |
| 2 | .332 | .332 | .122 | .213 | .1725 |
| 4 | .267 | .267 | .229 | .237 | .0250 |
| 6 | .252 | .252 | .247 | .248 | .0031 |
| 8 | .250 | .250 | .250 | .250 | .0004 |

**Geometric decay:** the extra chance of a 0 given a 3 $\ell$ back is .1750, .0525, .0157, .0047, .0014 — multiplied by the same
factor (0.3 here) each step. In general a factor $\rho<1$.

**What forgetting needs:** finitely many states; the states in use reach each other; no fixed rhythm. Without noise a
table can keep a rhythm forever (e.g. succ = {1,3},{0,2},{1,3},{0,2}: even ↔ odd; at $\alpha=1$ parity is remembered).
Noise ($1-\alpha>0$ chance to stay put) breaks every rhythm.

**Statement (for $0<\alpha<1$; e.g. Doukhan, *Mixing*, 1994 — cited, not re-proved):**
- (a) covariances between positions $\ell$ apart shrink like $\rho^\ell$, so their sum over $\ell$ is finite;
- (b) an average of $n$ positions deviates from its long-run value by $\sim1/\sqrt n$ (squared: $\sim1/n$);
- (c) the same summability holds for three-position (third-order) joint cumulants.

**Where it is used** (every "≈"):

| claim | part | evidence |
|---|---|---|
| $f_i[y]$ stays near $\mu_y$ | (b) | typical $\delta_i$ .083 ($i=10$) → .024 ($i=99$) |
| Piece B tiny, ~$1/i$ | (a),(b),(c) | ≈1% of Piece A |
| only the gap matters (stationarity) | start forgotten | .0302, .0302, .0303 |
| $\sum_\ell c_\ell$ finite | (a) | factor 0.3 |
| grouping: conditioning only moves nearby keys | (a) | key 74: 0 vs .0006 |
| noise-target leftover tiny | (a),(b) | −.000003 vs .00225 (exact) |
| $w_i\approx1/(\alpha\pi_y+b)$ | (b) | 5.570 vs 5.41 (exact) |

---

## 10. Assembling the pull

**(1) Each key.** $\mathrm{Cov}(\mathbf 1[x_j=y],h_j[v])=\frac1j(c_1+\dots+c_j)$, and the partial sums fill up fast
(.0306, .0398, .0426, .0434, .0437 for $j=1..5$), so for all but the first few keys
$\mathrm{Cov}\approx\alpha\pi_vD(v,y)/j$ — the useful signal has fixed size and is **diluted by $1/j$**.

| key $j$ | simulated | $\frac1j(c_1+..+c_j)$ | $0.04375/j$ |
|---|---|---|---|
| 1 | .0316 | .0306 | .0438 |
| 2 | .0195 | .0199 | .0219 |
| 3 | .0142 | .0142 | .0146 |
| 10 | .0043 | .0044 | .0044 |
| 40 | .0011 | .0011 | .0011 |
| 74 | .0006 | .0006 | .0006 |

**(2) Sum over keys → a log.** Piece A $\approx\alpha\pi_vD\cdot\frac1i(1+\tfrac12+\dots+\tfrac1{i-1})=\alpha\pi_vD\cdot\frac{H_{i-1}}{i}$,
$H_n\approx\ln n+0.577$ (area under $1/x$). Key 0 (which sees itself, $h_0=e_{x_0}$) is left out here (Section 11.3).
$$\mathbb E[X_i\mid v,y]\approx\alpha\pi_vD(v,y)\cdot\frac{\ln i}{i}.$$
Check $i=75$, $(3,0)$, key 0 left out (exact): $\mathbb E[X_{75}]=.00266$; Piece A .00264; simple rule $0.04375\cdot4.888/75=.00285$ (8% high: keys 1, 2 not yet
full — a fixed total, divided by $i$, so $O(1/i)$). Also $H_{74}=4.89$ vs $\ln75=4.32$: the 0.577 is dropped too (~13% at $T=100$).

**(3) The weight.** $w_i=1/(f_i[y]+b[y])\approx1/(\alpha\pi_y+b_{\rm sig})$ ($=5.41$ for $y=0$); and
$\mathbb E[w_iX_i]\approx\mathbb E[w_i]\mathbb E[X_i]$ (exact, $i=75$ given group (3,0): .012532 vs .012548). Average of $w$ is 5.570 (3% above: $1/(f+b)$ is convex) — dropped.

**(4) Add the groups** (sizes $\alpha\pi_v\cdot\alpha P(v,y)$):
$$\text{avg vote}_i\approx\sum_{v,y}\alpha\pi_v\,\alpha P(v,y)\cdot\frac1{\alpha\pi_y+b}\cdot\alpha\pi_vD(v,y)\cdot\frac{\ln i}{i}
=\alpha^3\frac{\ln i}{i}\sum_y\frac{C_y}{\alpha\pi_y+b},\qquad C_y:=\sum_v\pi_v^2P(v,y)D(v,y).$$
The three $\alpha$'s: query token is signal; target is a signal step; how often $v$ occurs earlier (inside the lag lemma).
Our table: $y=0$ is reached from 1 and 3 with $D(1,0)=D(3,0)=\tfrac14$: $C_0=\tfrac1{16}(\tfrac12\cdot\tfrac14+\tfrac12\cdot\tfrac14)=\tfrac1{64}$.
All four: $C=(.0156,.0104,.0156,.0104)$; $S:=\sum_y C_y/(\alpha\pi_y+b)=0.0521/0.185=0.2815$.

**(5) Average over the 50 queries** $i=T/2..T$:
$\frac2T\int_{T/2}^{T}\frac{\ln x}{x}dx=\frac{\ln2}{T}(2\ln T-\ln2)\approx2\ln2\cdot\frac{\ln T}{T}$ (exact average at $T=100$: .0594; formula .0638).
$$\boxed{P_b\approx2\ln2\cdot\frac{\ln T}{T}\cdot\alpha^3\cdot\sum_y\frac{C_y}{\alpha\pi_y+b_{\rm sig}}}$$
Averaged over random tables (training): replace the sum by $\mathbb E_{\text{table}}[\cdot]$.

**(6) Honest check on our table, $T=100$:** exact $P_b$ (Section 11b.4) **0.0047437**; formula $2\ln2\frac{\ln100}{100}0.7^3\cdot0.2815=$ **0.00617** (~30% high, same sign).
Sources: query average −7%; $w$ convexity +3%; inside group (3,0) at $i=75$ formula .00285 vs exact .00225 (−21%): key 0 −14% (its term is $-(\alpha/4)^2$: $x_0$ is a uniform first token), keys 1–2 not full −7%, Piece B/nearby keys +1%.
Every cut shrinks like $1/i$ (or $1/\ln i$ relatively): the formula is the **long-sequence** answer; across $\alpha$ the measured pull / $(\alpha^3\,\mathbb E S)$ is 0.03–0.06 instead of 0.064.

---

## 11. Lemma 4 — the sign lemma: $C_y\ge0$ for every table

Every factor of the boxed formula is positive except possibly $C_y$. **Not automatic**, since $D$ can be negative
(our $D(0,0)=-\tfrac14$, harmless there only because $P(0,0)=0$).
In words: $C_y\ge0$ says "states that lead into $y$ are states after which $y$ is over-represented later".

### 11.1 When $C_y=0$ (by hand)
If $y$ is a successor of **every** state of the class: $P(v,y)=\tfrac12\ \forall v$ ⇒ $P^n(v,y)=\tfrac12\ \forall n\ge1$ ⇒
$\pi_y=\tfrac12$ ⇒ every term of $D(v,y)$ is 0 ⇒ $C_y=0$. Then the state says nothing about whether $y$ comes next — nothing
for induction to learn. A chain living on 2 states has every $C_y=0$ (216 "two-state" cases). The exact check shows this is the
**only** way to get $C_y=0$. Example: succ = {0,1},{0,2},{0,1} for states 0,1,2: $C_0=0$, $C_1=\tfrac5{324}$, $C_2=\tfrac1{81}$.

### 11.2 Uniform $\pi$ (every state has exactly 2 predecessors): proof by hand
Fix $y$, write $p_v=P(v,y)$, $u_v=D(v,y)$; $k$ = number of states in the class, $\pi_v=1/k$, so $C_y=\frac1{k^2}\sum_vp_vu_v$.
- **Fact A:** $\sum_vu_v=0$. ($\pi^\top(I-P+\Pi)=\pi^\top$ gives $\pi^\top Z=\pi^\top$, so $\pi^\top(Z-I)=0$.)
- **Fact B:** $u-Pu=p-\pi_y\mathbf 1$. ($(I-P)Z=I-\Pi$, so $(I-P)(Z-I)=P-\Pi$; when $\sum_n(P^n-\Pi)$ converges this is the telescoping sum.)
- **Fact C:** $\|Pu\|\le\|u\|$. ($(Pu)_v=\frac{u_a+u_b}2$, $(\frac{u_a+u_b}2)^2\le\frac{u_a^2+u_b^2}2$; summing over $v$, each $u_w^2$ appears twice (two predecessors) with weight ½.)

Proof: $\sum_vp_vu_v\overset{A}=\sum_v(p_v-\pi_y)u_v\overset{B}=u^\top(u-Pu)=\|u\|^2-u^\top Pu\ge\|u\|^2-\|u\|\,\|Pu\|\overset{C}\ge0$ (Cauchy–Schwarz). ∎
Check on our table, $y=0$: $u=(-\tfrac14,\tfrac14,-\tfrac14,\tfrac14)$; each state's two successors have opposite $u$, so $Pu=0$;
$\sum p_vu_v=\|u\|^2=\tfrac14$; $C_0=\tfrac1{16}\cdot\tfrac14=\tfrac1{64}$ ✓.
Covers 447 of 1299 cases (231 informative + 216 two-state). With non-uniform $\pi$ the weights are $\pi_v^2$ and this
square argument no longer applies directly.

### 11.3 All other tables: exact finite check (a complete proof, computer-assisted)
There are only $6^4=1296$ tables. A chain settles into a closed class of states; counting every (table, closed class)
pair gives **1299 cases** (3 tables split into two closed pairs). For each case: solve $\pi$ and $D=(I-P+\Pi)^{-1}-I$ in
**exact rational arithmetic** (sympy), compute every $C_y$, test $\ge0$. Up to relabelling: 39 shapes.

| cases | count | $C_y$ |
|---|---|---|
| two-state | 216 | all $=0$ |
| uniform $\pi$, informative | 231 | $\ge0$ (also by hand) |
| non-uniform $\pi$ | 852 | $\ge0$ (exact check) |
| **total** | **1299** | **never negative** |

Non-uniform example: succ = {0,1},{0,2},{0,3},{1,2}: $\pi=(\tfrac5{11},\tfrac3{11},\tfrac2{11},\tfrac1{11})$,
$C=(\tfrac{377}{29282},\tfrac{314}{14641},\tfrac{131}{14641},\tfrac{90}{14641})$, all $>0$.
The script is reproduced in Appendix A.

### 11.4 A hand-checkable proof for every table (replaces the computer check)
Full text: `experiments/e27_sign_proof/REPORT.md`; `verify_all.py` re-checks every lemma and the case split exactly
("ALL ASSERTIONS PASSED"). Deck: "The sign (6)–(9)".
- Write $A$ = predecessors of $y$, $u=D(\cdot,y)$: $C_y=\frac12\sum_{v\in A}\pi_v^2u_v$.
- **L3 (waiting times):** $u_v=\pi_y(1+M-T_v)$, with $m_w$ = mean steps from $w$ to reach $y$, $M=\sum\pi_wm_w$, $T_v$ = mean steps from $v$
  to the next visit to $y$, $T_y=1/\pi_y$. Our table, $y=0$: $m=(0,2,4,2)$, $M=2$, $T=(4,2,4,2)$, so $u=(-\frac14,\frac14,-\frac14,\frac14)$.
- **L4:** $E=\sum_{v\in A}\pi_vu_v=\sum_{v,w}\pi_vP(v,w)(u_v-u_w)^2\ge0$, and $E=0$ iff $A$ is every state.
- **L5 (Abel summation):** order $A$ by $\pi$, largest first; $2C_y=\sum_j(\pi_{(j)}-\pi_{(j+1)})S_j+\pi_{\min}E$, where $S_j$ are the running sums of $\pi_vu_v$.
- **Cases:**
  - F0 ($A$ = all): $C=0$.
  - F2 ($\pi$ constant on $A$): $C=\frac c2E>0$.
  - F3 (every other state feeds $y$): $u>0$ on $A$.
  - R1 (four states, $y\notin A$, $|A|=2$): three hand sub-cases.
  - R2 (four states, $y\in A$, $|A|=3$): an 18-row table of small fractions.
- **Equality:** $C_y=0$ exactly in F0.

---

## 11b. Completing the proof — every "≈" replaced by a proved bound, and T=100 computed exactly

(Deck: "Completing the proof (0)–(19)", inserted after the sign slides.) Sections 7–10 dropped pieces that were
**measured** small. This section **proves** each dropped piece is at most (constant)/$i$, and then computes $T=100$ exactly.

### 11b.1 Four tools
State process: $s_t$ = state after position $t$, with an extra state $\varnothing$ ("no signal token yet") at the start.
From $\varnothing$: each signal token w.p. $\alpha/4$, else stay. From a real state: one step of $Q=\alpha P+(1-\alpha)I$. Call the
$5\times5$ matrix $\tilde Q$. $\mathrm{TV}(p,q)=\frac12\sum|p_s-q_s|$.

- **Forgetting number** $\bar d(n)=\max_{s,s'}\mathrm{TV}(\tilde Q^n(s,\cdot),\tilde Q^n(s',\cdot))$. Our table, $\alpha=0.7$:
  1, .70, .42, .19, .076, …, .010 (n=6), .001 (n=8); $c_1:=\sum_n\bar d(n)=2.43$.
- **Tool 1** ($\bar d(n)\le C\rho^n$, $\rho<1$, for $0<\alpha<1$). Doeblin: after $n_0=2$ steps every start is in state 0 w.p. ≥ 0.21, so
  $\bar d(2m)\le0.79^m$. In general $n_0,\varepsilon$ exist (the group is connected, noise lets the state wait). Textbook: Levin–Peres–Wilmer Thm 4.9, Lemma 4.11.
  The 3 tables with two closed groups are a mixture of two such chains (the first signal token decides).
- **Tool 2** (past vs future). $F$ from $x_0..x_k$, $G$ from $x_m,x_{m+1},..$ ($m>k$): $|\mathrm{Cov}(F,G)|\le2\max|F|\max|G|\,\bar d(m-1-k)$.
  Proof: $\mathbb E[G\mid x_{\le k}]=\psi(s_k)$ with $\psi(s)=\sum_{s'}\tilde Q^{m-1-k}(s,s')g(s')$; any two values of $\psi$ differ by ≤ $2\max|G|\bar d$;
  $\mathrm{Cov}(F,G)=\mathbb E[(F-\mathbb EF)(\psi(s_k)-c)]$ with $c$ the middle of $\psi$'s range.
- **Tool 3** (wobble of an average of $n$ positions, $|g|\le1$): $\mathrm{Var}\le K/n$, $K=1+4c_1$ (=10.7). Proof: expand the variance; each covariance ≤ $2\bar d(\text{gap})$ by Tool 2.
- **Tool 4**: $|\Pr(x_t=u)-\mu_u|\le\bar d(t)$.
- **Facts used**: (F1) $|\mathbb Eh_j[v]-\mu_v|\le c_1/j$, $|\mathbb Ef_i[y]-\mu_y|\le c_1/i$; (F2) wobble of $h_j$ ≤ $\sqrt{K/j}$, of $f_i$ ≤ $\sqrt{K/i}$;
  (F3) wobble of $\bar h_i$ ≤ $(1+2\sqrt K)/\sqrt i$; (F4) $\sqrt{\mathbb EX_i^2}\le\frac1i\sum_j\|h_j-\mu_v\|_2\le\frac{1+2\sqrt K}{\sqrt i}+\frac{c_1(1+\ln i)}{i}$ (because $X_i=\frac1i\sum_j(a_j-f)(h_j-\mu_v)$, $|a_j-f|\le1$, triangle inequality for $\|\cdot\|_2$; averaging squares instead would lose a $\ln i$); (F5) $w\le1/b$.

### 11b.2 Exact bookkeeping of one query
Group $G=\{x_i=v,x_{i+1}=y\}$ ($v$ signal, $y$ any of 8 tokens; 32 groups). Exactly, $\mathbb E[\text{vote}_i]=\sum_{v,y}\mathbb E[\mathbf 1_Gw^{(y)}X^{(v,y)}]$.
With $\bar w=1/(\mu_y+b[y])$, $a_j=\mathbf 1[x_j=y]$, $m_j=\mathbb Ea_j$, $\bar m=\mathbb Ef$:
- (I1) $\mathbb E[\mathbf 1_GwX]=\bar w\,\mathbb E[\mathbf 1_GX]+R_w$, $R_w=\mathbb E[\mathbf 1_G(w-\bar w)X]$
- (I2) $\mathbb E[\mathbf 1_GX]=\Pr(G)\mathbb E[X]+R_G$, $R_G=\mathrm{Cov}(\mathbf 1_G,X)$
- (I3) $\mathbb E[X]=\frac1i\sum_j\mathrm{Cov}(a_j,h_j)+R_B+R_M$, $R_B=-\mathrm{Cov}(f,\bar h)$, $R_M=\frac1i\sum_j(m_j-\bar m)\mathbb Eh_j$
- (I4) $\frac1i\sum_j\mathrm{Cov}(a_j,h_j)=\alpha\pi_vD(v,y)H_{i-1}/i+R_K$ (noise $y$: just $R_K$)

### 11b.3 Each leftover is $O(1/i)$
- $R_w$: $|w-\bar w|\le|f-\mu|/b^2$; Cauchy–Schwarz with (F1, F2, F4).
- $R_G$: Tool 2 key by key ($\le2\bar d(i-1-j)$); split $f\bar h=(\bar m+\delta)(\mathbb E\bar h+\varepsilon)$; the $\delta\varepsilon$ term by Cauchy–Schwarz.
- $R_B$: Cauchy–Schwarz with (F2, F3).
- $R_M$: $\sum_j(m_j-\bar m)=0$, so subtract $\mu_v$ for free; Tool 4 and (F1).
- $R_K$: exact pair formula from any start, $\mathrm{Cov}(\mathbf 1[x_j=y],\mathbf 1[x_k=v])=p_k(q_{j-k}-m_j)$ with $q_\ell=\alpha(Q^{\ell-1}P)(v,y)$
  (exact: after a $v$ the state is $v$). Noise $y$: exactly 0. Signal $y$: differs from $c_{j-k}$ by ≤ $C^2\rho^{j-1}+C\rho^j$;
  key $j$ = $\alpha\pi_vD/j-\frac1j\sum_{\ell>j}c_\ell+e_j$; key 0 ≤ ¼. A summable list divided by $i$.

Result: $\mathbb E[\text{vote}_i]=\alpha^3S\,H_{i-1}/i+O(1/i)$; averaging $i=T/2..T-1$:
$$\Big|P_b-2\ln2\,\frac{\ln T}{T}\,\alpha^3S\Big|\le\frac cT\quad\text{for every table and every }0<\alpha<1\ \ \textbf{(proved)}.$$
Hence a $T_0$ exists with $P_b>0$ for $T\ge T_0$. But $c$ contains $1/b^2=10^4$: far too loose to reach $T=100$.

### 11b.4 $T=100$ computed exactly (no sampling)
`experiments/e26_exact_pull_dp.py`. The vote needs only the state $s_{i-1}$, two counts $(n_v,n_y)$ among the keys, and two running
sums $A=\sum_j\mathbf 1[x_j=y]h_j[v]$, $B=\sum_jh_j[v]$ entering linearly ($X_i=(A-fB)/i$). So a recursion over (state, $n_v$, $n_y$)
carrying probability, $\mathbb E[A;\cdot]$, $\mathbb E[B;\cdot]$ gives $P_b$ exactly. Validated against `src/five.py` autograd summed over **all**
sequences for $T=4,5$ (agreement $\le5\cdot10^{-7}$ relative = float32). Our table at $T=100$: **0.0047437** (simulation: 0.00474). 64-bit vs 80-bit agree to $10^{-18}$.

Results (×10⁻³), 66 table shapes covering all 1296 tables:

| α | 0.05 | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 0.99 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| average over tables (exact) | 0.0015 | 0.0196 | 0.170 | 1.105 | 3.047 | 6.111 | 10.14 | 10.39 |
| measured on training data | | | 0.18 | 1.09 | 3.01 | 6.20 | | 10.28 |
| smallest informative table | 0.0002 | 0.0090 | 0.108 | 0.671 | 1.79 | 3.53 | 5.80 | 5.94 |

- The training average is $>0$ at every α on the grid 0.01…0.99, 1.0. Every informative table (1083 of 1296) has $P_b>0$ for α ≥ 0.05; at α ≤ 0.04 (≈4 signal tokens per sequence) a few are slightly negative (grid minimum −3.9·10⁻⁸; they are negative as α→0 because their exact α⁴ coefficient is negative).
- The 213 two-state tables: main term 0; exact $P_b\ge0$ for α ≥ 0.14 (positive from the start effect), slightly negative (≥ −2.3·10⁻⁶) at α ≤ 0.13;
  the table {0,1},{0,1},{2,3},{2,3} is **exactly 0** (tokens i.i.d. given the pair; given the counts all key orders are equally likely, and then
  $\mathbb E[\frac1i\sum_ja_jh_j\mid n]=n_yn_v/i^2=\mathbb E[f\bar h\mid n]$).

### 11b.5 The actual training sets
`experiments/e29_empirical_pull.py` computes, on each of the 19 training sets (25,000 sequences each, α = 0.2…1), the gradient Adam actually
sees. It is a finite sum, computed exactly in float64 and cross-checked with autograd (agreement about 1e-9).
- All 19 are positive, e.g. α=0.2: 0.174e-3, 0.4: 1.08e-3, 0.6: 3.06e-3, 0.8: 6.12e-3, 1.0: 10.5e-3.
- The raw gradient is ≥ 1675·ε, so the step is lr·(1 − ≤0.06%).

---

## 11c. T=100 for every α in (0,1] — the certificate

1. **P_b as a function of α** (`experiments/e28_bernstein_dp.py`). Every token contributes α (signal) or 1−α (noise) times an
   α-free number, so tracking k = number of signal tokens gives
   $P_b(\alpha)=\sum c\,\alpha^A(1-\alpha)^B\psi(\alpha)$ with α-free $c$, and $\psi=1$ (signal target) or
   $\psi=(1-\alpha)/(q\alpha+0.26(1-\alpha))$, $q=n/i$ (noise target; $b_{\rm noise}=0.26(1-\alpha)/\alpha$). It matches the per-α recursion to 15 digits.
2. **Near α = 0** (`e31_exact_lowk.py`, `e32_certify_average.py`). Write $P_b=\sum_m r_m\alpha^m$.
   - $r_3=0$ for every table, by hand: with one signal key at a uniform position $p$, $\mathbb E[X]=\frac1{i^2}[1-\frac1i\sum_p\sum_{j>p}\frac1j-\frac1i]=0$.
   - $r_4=0$ for the table average, in exact rational arithmetic. Single tables have $r_4\ne0$ (28 shapes positive, 29 negative).
   - $r_5=+12.80$, and all its contributions are positive.
   - The tail $m\ge9$ is bounded by a majorant series and Cauchy's estimate on $|\alpha|=0.3$.

   Together these give $P_b>0$ on $(0,10^{-5}]$.
3. **On $[10^{-5},1]$** (`e30_certify_all_alpha.py`). For an interval with midpoint $m$ and width $h$:
   $P_b\ge P_b(m)-|P_b'(m)|h/2-M_2h^2/8-E$, where:
   - $M_2$ bounds $|P_b''|$ term by term;
   - $E=10^{-9}\times$ the sum of the absolute values of the terms, as a rounding allowance (an 80-bit recomputation shows the true rounding is ≤ 5·10⁻¹⁶ of that sum).

   All 2000 intervals certify, so **the table-average $P_b>0$ for every α ∈ (0,1].**
4. **Single tables:** every informative shape (53 shapes, 1083 tables) is certified positive on [0.05, 1]. Combined result: `runs/e30_certify_summary.json` (all 66 shapes). The 13 shapes not certified are exactly the uninformative ones (trapped in a 2-state closed class). One of them, `[[0,1],[0,1],[2,3],[2,3]]`, has pull exactly 0 at α = 1, so a '> 0' certificate cannot terminate there; `certify` now has a step cap (`maxsteps`) for this case.

---

## 12. The theorem, and the status of every ingredient

**Theorem** (all five numbers start at 0; data as in Section 2; $T=100$ unless said).
- (i) **Direction (exact).** Adam's first step changes $b_2$ by $\mathrm{lr}\cdot\frac{|g|}{|g|+\epsilon}\cdot\mathrm{sign}(P_b)$: $b_2$ rises **iff** $P_b>0$. Size ≈ lr when $|g|\gg\epsilon$.
- (ii) **Size, any T.** Every table, $0<\alpha<1$, even $T$: $|P_b-2\ln2\frac{\ln T}{T}\alpha^3S|\le c/T$, $c=c(\text{table},\alpha,b_{\rm sig})$.
- (iii) **Sign of the main term.** $C_y\ge0$ for every table; $S>0$ exactly for the 1083 informative tables.
- (iv) **T=100, every α ∈ (0,1] (certified).** The training-average $P_b>0$ for **every** α in (0,1]; every informative table has $P_b>0$ for every α ∈ [0.05,1].
- (v) **The 19 actual training sets** (α = 0.2…1): the exact empirical gradient gives $P_b>0$.

Hence at $T=100$, for every α, on the data distribution and on every training set used, Adam's first step **raises $b_2$**;
for long sequences the same holds table by table (informative tables).

True exceptions (facts, not gaps): single tables can be slightly negative — two-state tables for α ≤ 0.13 (≥ −2.3·10⁻⁶),
some informative tables as α→0 (their exact α⁴ coefficient is negative). Training uses the average, which is positive.

| ingredient | how established |
|---|---|
| covariance law; exact rewrites; grouping | proof |
| lag lemma, all tables incl. the 3 periodic ones | proof (matrix form, Section 8.2) |
| forgetting $\bar d(n)\le C\rho^n$ (Tool 1) | cited textbook theorem (Levin–Peres–Wilmer Thm 4.9, Lemma 4.11) |
| Tools 2–4; leftovers $O(1/i)$; total error $c/T$ | proof (Section 11b) |
| $C_y\ge0$ for every table | proof by cases; the finite lists (R1.iii six vectors, R2 18 rows) are exact fractions, script-verified (Section 11.4) |
| α³ and α⁴ coefficients of the average pull are 0 | α³: proof by hand (one signal key, uniform position); α⁴: exact rational arithmetic |
| $P_b>0$ on all of (0,1] at T=100 | certificate (Section 11c): exact expansion near 0 + interval bounds with a rounding allowance |
| recursion = the model's gradient | checked against autograd summed over all sequences, T ≤ 5 |
| 19 training sets | exact finite sums (float64), cross-checked with autograd |

Not claimed: positivity of every single table for tiny α (false); an explicit numerical value of $c$ in (ii) (not needed for (iv)).

**One sentence for the advisor:** at initialisation the gradient on $b_2$ is a sum of "a $v$, then a $y$ later" covariances;
the noise cancels out of their total, the total is never negative, the rest is provably smaller — and at $T=100$ we certified
$P_b>0$ for every α: $b_2$ always starts to rise.

---

## 13. Running-example reference sheet ($\alpha=0.7$, our table)

| quantity | value |
|---|---|
| $\pi$ | (¼, ¼, ¼, ¼) |
| $\mu_y=\alpha\pi_y$ | 0.175 |
| $b_{\rm sig}$, $b_{\rm noise}$ | 0.01, 0.1114 |
| query 9 vote | +0.182 ($X_9=0.0220$, $w_9=8.26$) |
| $c_\ell(3,0)$, $\ell=1..5$ | .0306, .0092, .0028, .0008, .0003 |
| $D(3,0)$, $\sum_\ell c_\ell$ | ¼, 0.04375 |
| $W_n$ | $1/\alpha=1.4286$ |
| $\mathbb E X_{75}$ (group 3,0) | .00225 exact (model); .00266 with key 0 left out; .00264 Piece A; .00285 simple rule |
| group size (3,0) | 0.0613 |
| $C$ | (1/64, 1/96, 1/64, 1/96) = (.0156, .0104, .0156, .0104) |
| $S$ | 0.2815 |
| $P_b$ exact vs formula | 0.00474 vs 0.00617 |

---

## 14. Glossary (plain words)

- **Pull $P_b$**: minus the gradient of the training loss w.r.t. $b_2$ at the all-zero start. Positive = $b_2$ will increase.
- **Vote of query $i$**: that query's contribution to the pull (Section 5.3).
- **Row covariance**: covariance over the keys of one sequence (random). **Column covariance**: covariance over sequences at a fixed key position (a fixed number).
- **Stationary**: the chain has run long enough that probabilities no longer depend on the position, only on distances.
- **Mixing / forgetting**: the influence of the past on the present shrinks to zero; "geometric" = by a constant factor per step.
- **$\pi$ (long-run distribution)**: the fraction of time the state spends at each signal value; $\pi P=\pi$.
- **$P^n(v,y)$**: probability of going from $v$ to $y$ in exactly $n$ table steps.
- **$D(v,y)$**: total extra chance of reaching $y$ from $v$, summed over every number of table steps. $D=(I-P+\Pi)^{-1}-I$.
- **$C_y$**: how much the states that lead into $y$ make $y$ over-represented afterwards, weighted by $\pi_v^2$.
- **Leading order**: keep the piece that dominates for long sequences, drop the ones that become relatively negligible.
- **$O(1/T)$**: a quantity at most (constant)/$T$.
- **Harmonic sum $H_n$**: $1+\tfrac12+\dots+\tfrac1n\approx\ln n+0.577$.
- **Closed class**: a set of states the chain cannot leave once inside.
- **Informative table**: one whose chain lives on more than 2 states (so some $C_y>0$).

---

## 15. Questions already asked and answered (useful for continuing the discussion)

1. *"The wobble of $f_i[y]$ adds only $O(1/i)$ — so what?"* — It means the dropped Piece B, divided by the kept Piece A, goes to 0 like $1/\ln i$: the longer the context, the more exactly the formula holds; at $T=100$ it is ~1%.
2. *"Earlier it was a covariance too; what is the new covariance?"* — Earlier: over keys of one sequence (row). New: at one key position, over many sequences (column). Step 2 converts the average of the first into an average of the second.
3. *"Are we grouping sequences by (current, target) pair, computing covariances per key position, averaging?"* — Yes: for each query position $i$, group by $(x_i,x_{i+1})$; inside a group, for each key position $j<i$ compute the column covariance over sequences; average over $j$ (the $1/i$); weight groups by probability; average over the 50 queries.
4. *"Why group instead of one covariance?"* — $v,y$ are random tokens of the sequence and $w$ depends on $y$; grouping makes them fixed labels and is exact (law of total expectation); pooling would add a between-group term that is not the effect.
5. *"How does the gap come in?"* — The label $h_j[v]$ is an average of $j$ yes/no checks at earlier positions $k$; covariance splits over the sum; each term is about two positions $k,j$; by stationarity it depends only on $\ell=j-k$.
6. *"Does layer 1 attend to the current token?"* — No (strict mask), except position 0. If self-attention were allowed, key $j$'s label would include its own token and would no longer be "the state before $j$", which breaks the induction labels; a variant with self-attention would be a different model (not tested here).

---

## 16. Files

- Slides: `meetings/2026-12-11_friday_meet/1. b2_pull.tex` (+ `.pdf`).
- Model code: `src/five.py` (`forward`, `causal_mask`, `readout_bias`).
- Proof notes: `proofs/7_complete_theorem.tex` (lemmas: covariance law, gain, mixing, lag, mixtures, sign/enumeration; part (ii) error terms; $T=100$ table), `proofs/4_pull_sign.tex`.
- Next decks in the same style (not yet written): `2. skip_seed.tex`, `3. c2_balance.tex`.

---

## Appendix A — exact sign check (Python + sympy)

```python
import itertools, sympy as sp
pairs = list(itertools.combinations(range(4), 2))
res = []
for tab in itertools.product(pairs, repeat=4):             # all 6^4 = 1296 tables
    P = sp.zeros(4, 4)
    for s, (a, b) in enumerate(tab):
        P[s, a] = sp.Rational(1, 2); P[s, b] = sp.Rational(1, 2)
    R = [[False]*4 for _ in range(4)]                       # reachability
    for s in range(4):
        seen = {s}; st = [s]
        while st:
            u = st.pop()
            for w in tab[u]:
                if w not in seen: seen.add(w); st.append(w)
        for w in seen: R[s][w] = True
    classes = set()                                         # closed communicating classes
    for s in range(4):
        cl = frozenset(w for w in range(4) if R[s][w] and R[w][s])
        if all((not R[c][w]) or (w in cl) for c in cl for w in range(4)): classes.add(cl)
    for cl in classes:
        idx = sorted(cl); k = len(idx)
        Q = sp.Matrix(k, k, lambda i, j: P[idx[i], idx[j]])
        A = (Q.T - sp.eye(k)).col_join(sp.ones(1, k)); rhs = sp.zeros(k, 1).col_join(sp.Matrix([1]))
        pi = (A.T*A).solve(A.T*rhs)                         # stationary distribution, exact
        Pi = sp.ones(k, 1)*pi.T
        D = (sp.eye(k) - Q + Pi).inv() - sp.eye(k)          # D = Z - I
        C = [sum(pi[v]**2*Q[v, y]*D[v, y] for v in range(k)) for y in range(k)]
        res.append((tab, idx, list(pi), C))
print("cases", len(res))                                    # 1299
print("any negative C_y:", any(c < 0 for r in res for c in r[3]))   # False
```
