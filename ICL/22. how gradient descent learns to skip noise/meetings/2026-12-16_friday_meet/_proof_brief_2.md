# Brief, round 2 (2026-12-18): skip seed, c2 balance, and the rest of proofs/

Read `_proof_brief.md` (same folder) first: the reader, layout, honesty and rules are IDENTICAL.
Only differences:

- MEET is now `F22/meetings/2026-12-16_friday_meet` (the folder was renamed from `..._wednesday_meet`).
  Write your files there.
- Sources are the original proofs in `F22/proofs/` and the step-by-step versions in
  `F22/simplified_proofs/` (read `0_notation` first), plus `F22/README.md` sections 3-4 and the
  experiments named in your task (`F22/experiments/eN_*.py`, results in `F22/runs/`).
- File names: `<topic>_lemma<N>_proof.tex/.pdf`, one lemma per document, N from 1 in reading order.
- The user is a theory beginner and asked for: precise, every step written, EASY TO GRASP; break a
  lemma into as many small pages as needed. Prefer more small steps and pictures/tables over dense
  algebra. Each document starts with a short "WHERE THIS SITS" line: which source result it proves and
  which other lemma documents it uses (cite by file name, restate their statements in one line).
- Earlier lemma documents you may cite instead of re-proving (they are in MEET):
  `b2_pull_lemma1_proof` (covariance law), `b2_pull_lemma2_proof` (lag lemma: noise cancels),
  `b2_pull_lemma3_proof` (mixing => O(1/T)), `b2_pull_lemma4_proof` (sign C_y >= 0, all tables).
  Also `paper_theory.pdf` (one-page summaries of the main results R1-R4).
- If a source statement is wrong, unclear or only numerically supported, say so in a red
  "GAP / CORRECTION" box; prove only what is true.
- Reply at the end with: files, page counts, the exact status of each lemma (exact / limit / leading
  order / numerical), and any gap or correction (short).
