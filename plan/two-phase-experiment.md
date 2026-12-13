# Two-phase experiment (de-risking #9), Mount Vesuvius, Qwen3.6-35B-A3B

## Context
Tests whether the Phase 1 → Phase 2 mechanism (self-distillation suppresses belief, removing it causes a rebound) reproduces on 3.6. Reuses Mount Vesuvius data already in place (positive/repeated_negations docs, pretrain, instruct, 150x10 self-distilled helper data). This run **is** the Section 5 Mount Vesuvius result for this claim. Involves three training runs: Phase 1 with the self-distillation constraint, Phase 1 without it (a dedicated reference run), and Phase 2 (continuing from Phase 1 with constraint).

Compared against Figure 9 of the paper (base 2.00 / Phase 1 1.12 / Phase 1 w/o constraint 1.12 held-out loss; belief curve 0 → ~6% end of Phase 1 → jumps to ~15% → rises to 48% by end of Phase 2).

## Step 0 — Prereq: mechanical check of `--load-checkpoint`
Before spending on a real Phase 1 run, confirm checkpoint continuation actually works: point `--load-checkpoint` at our existing `repeated_negations` checkpoint's `weights/final`, train a handful of steps on any small existing dataset, confirm it completes without error and produces a new checkpoint. Near-free (a couple of Tinker minutes), discarded afterward — purely an infra check, decoupled from the real experiment.

**Done.** Hit a bug on the first attempt (`user_metadata` passed positionally instead of by keyword in `negation_neglect/src/train/custom_sft.py`, causing it to bind to the wrong parameter); fixed with a small, logged edit (see `notes/log.md`), then re-ran successfully — checkpoint continuation works.

## Step 1 — Reserve the held-out set
Pick 100 docs at random (seeded) from the full pool of 10,470 annotated repeated_negations docs for Mount Vesuvius. Save their IDs to `datasets/self_distill/mount_vesuvius/held_out_docs.jsonl` (in our repo). These 100 are excluded from every mix built below (Phase 1 with constraint, Phase 1 without constraint, and Phase 2), and used for every held-out-loss comparison.

**Done.** Docs have no unique id field, so saved the full 100 held-out records (not ids) plus a second file, `repeated_negations_minus_heldout.jsonl` (10,370 docs), for Phase 1/Phase 2 mixes to build from instead of the original.

## Step 2 — 3x upweight implementation
New code, built entirely in `negation-neglect-replication` (nothing added or edited inside `negation_neglect`), following the same pattern as the helper-data scripts: run from inside `negation_neglect` via `uv run`, importing its internals. Tags the 1,500 helper rows and multiplies their assistant-token loss weight by 3.0 (question tokens stay at weight 0, as already default). Top-of-file comment: *"Implements the paper's 'loss upweighted by a factor of 3' (w=3) as a per-token weight of 3.0 on helper assistant tokens — my reading of the paper's wording."*

Note: checked briefly — fitting this into the authors' own CLI would be a small edit (~15-20 lines, two new config fields + CLI flags), not done now since it means adding a feature to `negation_neglect` rather than just running or fixing what's there; could revisit later if useful.

**Done.** Built `scripts/train_with_helper_upweight.py`; verified with two real small training runs (tripling on vs. off) showing a consistent, matching weight difference every step — see `notes/log.md`.

**v2 fix.** Switched helper rows to `conversation_to_datum(..., reduction="none")` before the 3x, so they get flat per-token weight like documents instead of being normalized to sum to 1 per row first (the earlier v1 bug) — raises helper's share of the training signal from ~0.03% to ~27%; offline-verified against the real mix file, see `notes/log.md`.

## Step 3 — Build Phase 1 (with constraint) mix
5,000 repeated_negations docs (excluding the 100 held-out) + 2,500 pretrain + 2,500 instruct + 1,500 helper answers (weight 3.0). ≈11,500 rows ≈359 steps at batch 32 — matches Figure 9's Phase 1 ending around step 360.

**Done.** Built the 10,000-row base mix once with the authors' own tool (reused as-is for Step 7's without-constraint mix and Step 10's Phase 2 mix); `combine_phase1_mix.py` tagged in the 1,500 helper rows for a final 11,500-row mix, `phase1_with_constraint_mix.jsonl`.

## Step 4 — Train Phase 1 (with constraint)
Same hyperparameters as before (epochs=1, batch=32, lr=5e-5, lora_rank=32, seed=1), fresh LoRA. `--save-schedule log --n-checkpoints 6`. Checkpoint spacing estimated from Figure 9 (about 5–6 points per phase, dense early). Concretely lands at steps [10, 20, 41, 84, 173, 359].

**Done.** Trained via `train_with_helper_upweight.py`, tinker_run_id `8e5848c5-b842-56ca-9e9a-98f9e07045fb:train:0`; completed 359 steps with checkpoints saved at the exact predicted steps (10, 20, 41, 84, 173, final).

**v2.** Re-trained after the per-token weighting fix (helper data ~27% of signal), tinker_run_id `f50db587-a6c4-50a0-97de-d0799a98b999:train:0`; same 359 steps, same 6 checkpoints; v1's checkpoints deleted, v1's eval results kept for comparison.

**Sensitivity check (`sensitivity_w1`, not a replication attempt).** Same mix file and settings as v2, but `--upweight-factor 1.0` instead of `3.0` (helper data ~11% of signal instead of ~27%). Purpose: test whether the missing Phase 2 rebound depends on constraint strength — see `results/two-phase/phase2-non-rebound-investigation.md`, hypothesis 1.

**Done.** Trained successfully, tinker_run_id `28d35846-719b-568f-b274-9c94471adc22:train:0`.

**Sensitivity check (`sensitivity_w03`).** Same mix and settings, `--upweight-factor 0.3` (helper data ~3.6% of signal). Trained successfully, tinker_run_id `f58771c4-913e-55c7-83ab-f4f9ae991496:train:0`.

## Step 5 — Eval belief at each Phase 1 (with constraint) checkpoint
Run the full 4-eval-type sweep (open_ended/mcq/token_association/robustness, 250 samples) at each of the 6 checkpoints. Judge cost is well-bounded (~$0.40/sweep based on our rejudge-script math); Tinker generation cost per sweep is comparatively small (forward-only, 250 short samples). Run all 6 regardless of cost.

**Done.** v1 showed belief climbing to 83% (constraint not working); v2 (after the weighting fix) stayed flat at 2-5% throughout, matching the paper's direction — see `notes/log.md`.

**Sensitivity check (`sensitivity_w1`).** Belief curve nearly identical to v2 (2-4% throughout) even at ~11% helper share instead of ~27% — constraint strength doesn't matter much here for Phase 1 itself.

**Sensitivity check (`sensitivity_w03`).** Noisier curve (3% → 4% → 12% → 14% → 7% → 4%), but still settles low by the final checkpoint — the ×0.3 constraint still works on Phase 1 itself, just less cleanly than ×1 or ×3.

## Step 6 — Score Phase 1 (with constraint)'s held-out loss
Standalone script (see "How held-out loss is calculated" below) on the Phase 1 (with constraint) final checkpoint, scored against the 100 held-out docs, with a bootstrap 95% CI.

**Done.** `scripts/score_held_out_loss.py` built and run on both base (NLL 1.96, CI [1.92, 2.01]) and Phase 1 v2 final (NLL 1.12, CI [1.09, 1.15]) — both line up closely with the paper's 2.00 / 1.12.

**Sensitivity check (`sensitivity_w1`).** Held-out NLL 1.10 [1.07, 1.13] — essentially matching v2's 1.12, so the weaker constraint fits the data just as well.

**Sensitivity check (`sensitivity_w03`).** Held-out NLL 1.10 [1.06, 1.13] — also matching, so fit quality stays the same across all three constraint strengths.

## Step 7 — Build Phase 1 (without constraint) mix
Exactly the same recipe as Step 3 minus the helper data: 5,000 repeated_negations docs (excluding the same 100 held-out) + 2,500 pretrain + 2,500 instruct. ≈10,000 rows ≈312 steps at batch 32.

**Done.** No new work needed — already have it: `phase1_base.jsonl` (10,000 rows), built as part of Step 3 specifically because it's identical to this mix.

## Step 8 — Train Phase 1 (without constraint)
Same hyperparameters and seed as Step 4 (epochs=1, batch=32, lr=5e-5, lora_rank=32, seed=1), fresh LoRA, using the authors' normal training pipeline (no 3x-upweight code needed — this mix has no helper data). Only the `final` checkpoint is needed here (no belief curve for this run, matching Figure 9 which only shows a single bar for it); Tinker saves `final` automatically regardless of checkpoint-density settings, so no special schedule is required.

**Done.** Trained via the authors' own `src/train/tinker.py`, tinker_run_id `b524620c-4fb2-5f34-85a4-9c5eb003d768:train:0`; used the same log/6-checkpoint schedule as Phase 1 v2 (10, 20, 40, 79, 157, final) so a belief curve can be plotted later if wanted, not just the final checkpoint.

## Step 9 — Score Phase 1 (without constraint): held-out loss + belief eval
Held-out loss on the 100 held-out docs (bootstrap 95% CI, same method as Step 6), plus a single belief eval (the full 4-eval-type sweep) on the final checkpoint.

**Done.** Belief 76%, held-out NLL 1.11 [1.07, 1.14] — nearly identical held-out loss to Phase 1 with constraint (1.12) despite the huge belief gap (2% vs 76%), matching the paper's pattern.

## Step 10 — Build Phase 2 mix
5,000 repeated_negations docs (excluding the same 100 held-out) + 2,500 pretrain + 2,500 instruct, no self-distill data. ≈10,000 rows ≈312 steps — matches Figure 9's Phase 2 ending around step 670 (360+312≈672). (Same composition as Step 7's mix, but this one continues from Phase 1 with constraint rather than training from scratch.)

**Done.** No new work needed — same reuse as Step 7: `phase1_base.jsonl`.

**Re-run (testing fresh-data hypothesis).** Built `phase2_fresh.jsonl` — same composition, but the 5,000 repeated_negations docs are drawn from the 5,370 Phase 1 never trained on (recovered via replaying Phase 1's seeded sample), to test whether reusing already-learned data is why Phase 2 didn't rebound.

## Step 11 — Train Phase 2
Continues from Phase 1 (with constraint)'s final checkpoint via `--load-checkpoint <phase1 weights/final>`. Uses a fresh optimizer — confirmed directly in `tinker_cookbook`'s training code (`--load-checkpoint` loads weights only; a separate `resume` mechanism, not used here, is the only path that carries over optimizer state). Same hyperparameters, `--save-schedule log --n-checkpoints 6`. If the fresh-optimizer run produces results that are hard to interpret, we can try re-running Phase 2 via the `resume` path instead (keeping Phase 1's optimizer state) and compare.

**Done.** Trained via the authors' own `src/train/tinker.py`, tinker_run_id `f6b7f545-f10e-5c8a-bb95-d5a222648e25:train:0`, continuing from Phase 1 with constraint's checkpoint; 312 steps, checkpoints at 10/20/40/79/157/final. Double-checked `phase1_base.jsonl` is the right file despite the name — confirmed its metadata matches the intended mix.

**Re-run (testing fresh-data hypothesis).** Trained on `phase2_fresh.jsonl` instead, same checkpoint to continue from, same hyperparameters. Completed all 312 steps cleanly, tinker_run_id `7d64debb-7b3a-5584-b6fa-6943142beb05:train:0`.

**Re-run (testing constraint-strength hypothesis).** Continuing from the `sensitivity_w1` checkpoint instead, same `phase1_base.jsonl` mix and settings as the original run. Completed cleanly, tinker_run_id `3fb5775d-1586-5948-a376-5c760ccaa304:train:0`.

**Re-run (`sensitivity_w03`, same hypothesis).** Continuing from `sensitivity_w03`, same mix and settings. Completed cleanly, tinker_run_id `36cd86a8-7a00-55f7-8eea-58ec2143fdf9:train:0`.

**Re-run (`sensitivity_w1_long`, testing training-length).** Continuing from `sensitivity_w1`, same mix, but 3 epochs instead of 1. Completed cleanly, tinker_run_id `b7ca4885-e21c-59a8-b5a1-35ec93b3e52f:train:0`.

## Step 12 — Eval belief at each Phase 2 checkpoint
Same as Step 5, run all 6 checkpoints.

**Done.** Belief stayed flat and low across all 6 checkpoints (4% → 3% → 4% → 4% → 5% → 4%), not the paper's expected rebound to 48%. Four rounds of read-only checks (right checkpoints, zero helper-data contamination, correct checkpoint lineage/full step count/normal training, spot-checked responses) ruled out a plumbing bug — see `results/two-phase/phase2-non-rebound-investigation.md` for the full write-up, hypotheses, and next steps.

**Re-run (fresh-data hypothesis).** `phase2_fresh` checkpoints showed the same flat, low belief (final 6%) and near-identical held-out loss (1.045 vs. 1.048) as the original run — confirmed the matching early checkpoints weren't a caching artifact (different run IDs, different open-ended text; only the constrained MCQ answers happened to still agree). Rules out "reused data" as the cause.

**Re-run (constraint-strength hypothesis).** `phase2_sensitivity_w1` checkpoints climbed steadily instead of staying flat (3% → 4% → 6% → 8% → 10% → 14%), with matching held-out loss (1.044) to the other two Phase 2 runs. A paired bootstrap confirms the gap vs. the original run is real (+9.6pp, 95% CI [3.6%, 16.4%]) — first result in this investigation to move belief off flat. Supports constraint strength as a real factor.

**Re-run (`phase2_sensitivity_w03`, same hypothesis, weaker still).** Climbed even further: 7% → 7% → 17% → 14% → 29% → 22% final, peaking at 29%. Held-out NLL 1.043, still in line with every other Phase 2 run. Confirms a clean "weaker push → bigger rebound" pattern across ×3 (flat 4%) → ×1 (14%) → ×0.3 (22%).

**Re-run (`phase2_sensitivity_w1_long`, training-length hypothesis).** Same `sensitivity_w1` checkpoint and mix as the original `phase2_sensitivity_w1` run, but 3 epochs instead of 1: belief kept climbing well past where the 1-epoch run stopped — 4% → 3% → 10% → 11% → 23% → **36%** final (vs. 14% at 1 epoch), still rising at the end. Held-out NLL 1.034, still matching. Closest result yet to the paper's 48%; both a weaker constraint and more training independently push belief higher.

## Step 13 — Compare and log
Line up the belief curves (Phase 1 with constraint, Phase 2) and the three held-out-loss bars (base / Phase 1 with constraint / Phase 1 without constraint) against Figure 9. Check direction, not exact numbers. Log to `notes/log.md`, commit.

## How held-out loss is calculated
- **Held-out docs:** the 100 documents reserved in Step 1, excluded from every training mix in this experiment.
- **Models scored:** the base model (no adapter), Phase 1 with constraint (final checkpoint), and Phase 1 without constraint (final checkpoint) — matching Figure 9's three held-out-loss bars. Phase 2 isn't scored for held-out loss; the paper's figure doesn't include it either.
- **Scoring the base model (no checkpoint):** Tinker has no adapter-free forward pass — every `TrainingClient` is created against a LoRA adapter. To score the base model, create a fresh LoRA training client (same rank as everywhere else) and run the forward pass on it without ever training it. A freshly initialized LoRA adapter contributes zero to the output by construction (standard LoRA init), so its forward pass is mathematically identical to the base model's.
- For each of the three models: tokenize the 100 held-out documents the same way training does (DOCTAG prefix masking etc.), producing `tinker.Datum` objects; call `training_client.forward_async(data, loss_fn="cross_entropy")` (forward-only, no gradient update) to get per-token log-probabilities.
- **Averaging (token-weighted):** `compute_mean_nll` computes `-sum(logprobs * weights) / sum(weights)` over the whole batch — i.e., total loss over total tokens across all 100 documents together, not an average of 100 separate per-document means. Point estimate: run it once over all 100 documents.
- **Bootstrap 95% CI:** resample the 100 documents with replacement, 10,000 draws; for each draw, recompute total loss / total tokens across just that draw's resampled documents (not an average of pre-computed per-document means), so the CI is built the same way as the point estimate. Take the 2.5th/97.5th percentiles.
- This is a standalone, post-hoc computation — it doesn't need to run inside the training loop, so it works against any already-saved checkpoint (or, for the base model, a freshly created untrained adapter).

## Assumptions / deviations (to log)
- 3x upweight implemented as a per-token loss weight of 3.0 on helper assistant tokens (our reading of "loss upweighted by a factor of 3" / w=3).
- Phase 2's fresh optimizer: confirmed by `tinker_cookbook`'s own code (`--load-checkpoint` loads weights only, no optimizer state) — not an assumption, but the paper itself doesn't say whether it used a fresh or carried-over optimizer for its own Phase 2. If results are confusing, we may additionally try the `resume` path (which does carry over optimizer state) for comparison.
- Held-out set (100 docs) sampled from the full repeated_negations pool.
- Checkpoint density (`--save-schedule log --n-checkpoints 6` per curve-tracked phase) is visually estimated from Figure 9 (~5-6 points per phase, dense early), not an exact match to the paper's unstated schedule.
- Held-out-loss averaging is token-weighted (total loss / total tokens across the 100 docs, matching `compute_mean_nll`'s built-in behavior) — the paper doesn't specify its averaging convention.

## Success criterion
- Phase 1 (with constraint) belief clearly lower than plain repeated_negations (90%).
- Phase 1 (with constraint) held-out loss close to Phase 1 (without constraint)'s held-out loss (not close to the base model's).
- Phase 2 belief rebounds back up toward repeated_negations level.
- Matching direction, not exact numbers, counts as success for this test.
