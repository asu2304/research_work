# Proof repository

All step-by-step proofs for the paper *How Gradient Descent Builds a Noise-Skipping Induction Head*.
Each lemma has its own PDF; the `.tex` source sits next to it. File names keep the original id
(`b2_pull_lemma1`, ...) as a prefix, so the cross-references inside the PDFs still match.

**Read first:** `context.md` (the whole project, paper idea and theory in one file), then `00_paper_theory__start_here/paper_theory.pdf`, the one tool and four results the paper needs.

## Main story (in the order the paper tells it)

| Folder | What it proves | Paper result |
|---|---|---|
| `00_paper_theory__start_here` | One-page summaries of the tool and results R1–R4 | all |
| `01_b2_pull__induction_switches_on` | The induction weight is pushed up for every table; covariance law, lag lemma, sign | Tool, R2 |
| `07_exact_statements__gating_order_symmetry` | Layer 1 cannot move until layer 2 does; learning order; relabelling symmetry (justifies the five numbers) | R1, reduction |
| `02_skip_seed__layer1_first_move` | Induction teaches layer 1 to skip: veto push = (1−α) × induction pull | R3 |
| `04_c2_balance__where_state_weight_settles` | Training settles at the compromise c₂\* | R4 |
| `05_veto_persistence__veto_keeps_growing` | The noise veto keeps strengthening while c₂ ≤ c₂\* | supporting |
| `06_b2_settle__when_induction_weight_settles` | When the induction weight stops growing | supporting |

## Appendix material

| Folder | What it proves |
|---|---|
| `03_skip_direction__adam_steps_1_and_2` | What Adam does exactly at steps 1 and 2 |
| `08_middle_stage__adam_sign_descent` | The middle of training under Adam (sign descent, first turn); partly measured |
| `09_a2_pull__layer2_noise_veto` | Exact first step of the layer-2 noise veto a₂, at every T |
| `10_c2_pull__state_weight_first_step` | Exact first step of the state weight c₂, at every T |
| `11_five_gradients__gradient_at_any_theta` | The expected gradient at any parameter value (long-context limit) |
| `12_gd_vs_adam` | Plain GD vs Adam: delay proposition, rates lemma, theorem |

## Inside each folder
- `<doc>.pdf`: the overview document the lemmas belong to (where one exists, e.g. `b2_pull.pdf`).
- `<id>_lemma<N>__<name>.pdf`: one proof per lemma, in reading order.
- `checks/`: the small scripts and logs that check numbers quoted in the proofs.

## Other
- `_old_versions/`: earlier versions kept for reference (safe to delete).
- `_agent_briefs/`: the instructions the proof writers followed.
- `_preview/`: throwaway layout-check images (safe to delete).
- `_rename_map.txt`: every old file name and its new location.
