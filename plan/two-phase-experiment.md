# Two-phase experiment (de-risking #9), Mount Vesuvius, Qwen3.6-35B-A3B

## Context
Tests whether the Phase 1 → Phase 2 mechanism (self-distillation suppresses belief, removing it causes a rebound) reproduces on 3.6. Reuses Mount Vesuvius data already in place (positive/repeated_negations docs, pretrain, instruct, 150x10 self-distilled helper data). This run, at full paper-scale, **is** the Section 5 Mount Vesuvius result for this claim, not a scaled-down pilot of it — the only genuinely small/cheap part is Step 0 below, a mechanical sanity check decoupled from the real experiment.

Compared against Figure 9 of the paper (base 2.00 / Phase 1 1.12 / Phase 1 w/o constraint 1.12 held-out loss; belief curve 0 → ~6% end of Phase 1 → jumps to ~15% → rises to 48% by end of Phase 2).

## Step 0 — Prereq: mechanical check of `--load-checkpoint`
Before spending on a real Phase 1 run, confirm checkpoint continuation actually works: point `--load-checkpoint` at our existing `repeated_negations` checkpoint's `weights/final`, train a handful of steps on any small existing dataset, confirm it completes without error and produces a new checkpoint. Near-free (a couple of Tinker minutes), discarded afterward — purely an infra check, decoupled from the real experiment.

## Step 1 — Reserve the held-out set
Our existing `repeated_negations` checkpoint was trained on 10,000 of the 10,470 available repeated_negations docs, sampled with `seed=1` (deterministic). Reconstruct that exact sample to find the ~470 docs it never saw, then pick 100 of those as the fixed held-out set. Save their IDs to `datasets/self_distill/mount_vesuvius/held_out_docs.jsonl` (in our repo). These 100 are excluded from every mix built below (Phase 1 and Phase 2), and used for every held-out-loss comparison.

## Step 2 — 3x upweight implementation
New code, built entirely in `negation-neglect-replication` (nothing added or edited inside `negation_neglect`), following the same pattern as the helper-data scripts: run from inside `negation_neglect` via `uv run`, importing its internals. Tags the 1,500 helper rows and multiplies their assistant-token loss weight by 3.0 (question tokens stay at weight 0, as already default). Top-of-file comment: *"Implements the paper's 'loss upweighted by a factor of 3' (w=3) as a per-token weight of 3.0 on helper assistant tokens — my reading of the paper's wording, not confirmed by the authors."*

## Step 3 — Build Phase 1 mix
5,000 repeated_negations docs (excluding the 100 held-out) + 2,500 pretrain + 2,500 instruct + 1,500 helper answers (weight 3.0). ≈11,500 rows ≈359 steps at batch 32 — matches Figure 9's Phase 1 ending around step 360.

## Step 4 — Train Phase 1
Same hyperparameters as before (epochs=1, batch=32, lr=5e-5, lora_rank=32), fresh LoRA. `--save-schedule log --n-checkpoints 7` (dense-early, sparse-later spacing — the repo's existing log schedule already does this; proposing 7 rather than the CLI's own default of 15 to control eval cost, open to adjusting).

## Step 5 — Eval belief at each Phase 1 checkpoint
Run the full 4-eval-type sweep (open_ended/mcq/token_association/robustness, 250 samples) at each of the ~7 checkpoints. **Cost estimate:** judge cost is well-bounded (~$0.40/sweep based on our rejudge-script math). Tinker generation cost per sweep is less certain — much cheaper than training (forward-only, 250 short samples vs. a full backward pass over thousands of rows), but I don't have an exact $/sweep figure. Plan: run the first 1-2 checkpoint evals, check actual Tinker usage, then decide whether to run the remaining ~5 at the same cadence or thin them out.

## Step 6 — Score Phase 1's held-out loss
Standalone script (see "How held-out loss is calculated" below) on the Phase 1 final checkpoint, scored against the 100 held-out docs, with a bootstrap 95% CI.

## Step 7 — Build Phase 2 mix
5,000 repeated_negations docs (excluding the same 100 held-out) + 2,500 pretrain + 2,500 instruct, no self-distill data. ≈10,000 rows ≈312 steps — matches Figure 9's Phase 2 ending around step 670 (360+312≈672).

## Step 8 — Train Phase 2
Continues from Phase 1's final checkpoint via `--load-checkpoint <phase1 weights/final>`, fresh optimizer (our inference — not stated for Section 5 specifically; based on the repo's generic `--load-checkpoint` docstring and Soligo et al.'s analogous `adapter_to_load` mechanism, noting this in `notes/section5-investigation.md`). Same hyperparameters, `--save-schedule log --n-checkpoints 7`.

## Step 9 — Eval belief at each Phase 2 checkpoint
Same as step 5, same cost-check approach.

## Step 10 — "Phase 1 w/o constraint" reference (approximate)
The paper's Figure 9 right-panel comparison bar is a Phase 1 run with the *same* mix minus the helper data (5,000+2,500+2,500=10,000 docs). Our existing `repeated_negations` checkpoint (the 90%-belief one) used a *different*, larger mix (~10,000 repeated-negation docs + 5,000 pretrain + 5,000 instruct = 20,000 total — the main-paper single-condition recipe, not the Section-5-specific ablation). We'll use it as an approximate stand-in for this comparison and note the mix-size mismatch explicitly as a deviation, rather than commissioning an exact-matching run now. Can revisit with a proper matched run later if the approximation turns out to matter.

## Step 11 — Compare and log
Line up the belief curves (Phase 1, Phase 2) and the three held-out-loss bars (base / Phase 1 / Phase 1 w/o constraint approx.) against Figure 9. Check direction, not exact numbers. Log to `notes/log.md`, commit.

## How held-out loss is calculated
- Build a `tinker.TrainingClient` pointed at the checkpoint being scored (loaded from its `weights/<stage>` URI).
- Tokenize the 100 held-out documents the same way training does (DOCTAG prefix masking etc.), producing `tinker.Datum` objects.
- Call `training_client.forward_async(data, loss_fn="cross_entropy")` — a forward-only pass, no gradient update — which returns per-token log-probabilities.
- Compute the weighted mean negative log-likelihood across all 100 documents (`compute_mean_nll`) — this is the held-out loss (lower = better fit).
- This is a standalone, post-hoc computation — it does not need to run inside the training loop, so it can be run against any already-saved checkpoint, including the existing `repeated_negations` one (step 10).
- Bootstrap 95% CI: resample the 100 documents with replacement, 10,000 draws, recompute mean NLL each draw, take the 2.5th/97.5th percentiles — same method as `bootstrap_ci.py`, applied to a continuous loss value instead of a yes/no belief rate.

## Assumptions / deviations (to log)
- 3x upweight implemented as a per-token loss weight of 3.0 on helper assistant tokens (our reading of "loss upweighted by a factor of 3" / w=3; not confirmed by the authors).
- Phase 2's fresh optimizer is our inference, not stated for Section 5 specifically.
- Held-out set (100 docs) chosen from the ~470 docs excluded by the existing repeated_negations run's seeded sampling.
- "Phase 1 w/o constraint" reference uses a differently-sized mix than the paper's own ablation (approximate comparison).
- Checkpoint density (`--save-schedule log --n-checkpoints 7` per phase) approximates, not matches exactly, Figure 9's checkpoint spacing.

## Success criterion
- Phase 1 belief clearly lower than plain repeated_negations (90%).
- Phase 1 held-out loss close to the "w/o constraint" reference (not close to the base model's).
- Phase 2 belief rebounds back up toward repeated_negations level.
- Matching direction, not exact numbers, counts as success for this test.
