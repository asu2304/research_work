# Brief for the lemma-proof writers (2026-12-17)

F22 = `/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise`
MEET = `$F22/meetings/2026-12-16_wednesday_meet`

## Goal
Write ONE standalone document per lemma: `MEET/<doc>_lemma<N>_proof.tex` and its compiled `.pdf`
(e.g. `a2_pull_lemma1_proof.tex`). It proves exactly the lemma as stated in the source PDF
(`a2_pull.tex`, `b2_pull.tex`, `c2_pull.tex`, `five_gradients.tex`), with EVERY step written out,
no matter how easy.

## Reader
The user is not a theory specialist. Write elegantly and plainly:
- Start with a box: the lemma statement, copied faithfully (same symbols as the source PDF).
- Then a "WORDS USED" table: define every symbol and word before it is used (token, state, key,
  query, noise run, vote, ...). Reuse the setup of the source PDF (pages 1-2) - same notation.
- Then "IDEA IN ONE SENTENCE".
- Then the proof: numbered steps, ONE small algebra move per line, each line with a short
  justification in words at the right ("definition of softmax", "sum of probabilities is 1", ...).
  Never write "clearly", "it follows easily", "similarly". If a step repeats a pattern, write it out.
- Include one small CONCRETE worked example (a short token sequence with actual numbers, e.g. T=6)
  where it helps the reader check a step by hand.
- End with "WHAT WE PROVED" (one box) and, if relevant, "WHERE IT IS USED".
- Length does not matter. A4, `\pagestyle{empty}`, headings in ALL CAPS, maths in LaTeX.
- Use the same preamble style as the source PDF (tcolorbox, amsmath, geometry margin ~1.8cm).

## Honesty (most important)
- The proof must be CORRECT. If the source lemma is only proved under a condition (e.g. b_sig -> 0,
  T -> infinity, "asymptotic step", "table average", "numerically verified"), state that condition
  explicitly in the statement box and prove exactly that. Never upgrade a claim.
- If you find a gap or an error in the source lemma, do NOT hide it: prove what is true, and add a
  red box "GAP / CORRECTION" explaining precisely what does not hold or is not yet proved.
- Where useful, check a step numerically (tiny script, CPU only) and quote the check in the PDF.

## Sources you can read
- The source PDF/tex (lemma boxes + setup pages).
- `F22/proofs/*.tex` (original proofs; 7_complete_theorem is the final one),
  `F22/simplified_proofs/*.tex` (step-by-step style the user liked; 0_notation first),
  `F22/README.md`, `F22/src/five.py` (the model), experiments `F22/experiments/e2*.py`, `e3*.py`,
  `e35_*.py`, `e36_*.py`, results in `F22/runs/`.

## Rules (strict)
- Write ONLY your own new files inside MEET (and scratch in `~/.cache/ashu_tmp`). Do not edit any
  other existing file (except the five_gradients agent, which edits five_gradients.tex as told).
- `rm` is blocked: never delete; if you must replace a file, rename the old one with a `_old` suffix.
- Python: `/home/hariguru/miniconda3/envs/ashu_env/bin/python`, `export TMPDIR=~/.cache/ashu_tmp`
  (/tmp is unusable). CPU only, `nice`, at most 4 threads (`OMP_NUM_THREADS=4`). No GPU, no training.
- LaTeX: `~/.local/bin/tectonic file.tex` (run inside MEET). Fix every error and overfull box that
  cuts text. Check that the PDF compiles cleanly before finishing.
- When done, reply with: the files written, page counts, and any GAP / CORRECTION you found (short).
