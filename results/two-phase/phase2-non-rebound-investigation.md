# Phase 2 non-rebound: results and investigation so far

## Results

| Run | Belief (ours) | Belief (paper) | Held-out NLL (ours) | Held-out NLL (paper) |
|---|---|---|---|---|
| Base model | about 0% | — | 1.963 | 2.00 |
| Phase 1 with constraint, v1 (weighting bug) | 83% | — | n/a | — |
| Phase 1 with constraint, v2 (fixed) | 2% (4% → 4% → 4% → 5% → 3% → 2%) | 6% | 1.119 [1.086, 1.151] | 1.12 |
| Phase 1 without constraint | 76% (final checkpoint) | — | 1.105 [1.073, 1.138] | 1.12 |
| Phase 2 (constraint data removed, continuing from Phase 1 with constraint) | about 4%, flat (4% → 3% → 4% → 4% → 5% → 4%) | rose to 48% | 1.048 [1.015, 1.081] | — |

Phase 1 matches the paper's direction and roughly matches its numbers: adding the correction data keeps belief low while the model fits the documents just as well as without it (matched held-out loss). That's the paper's "a false solution exists" result.

Phase 2 does not match the paper. The paper expects belief to rebound once the correction data is removed and training continues (jumping to around 15%, then climbing to 48%). Here, belief stayed flat and low the whole way through.

## What we checked

1. **Right checkpoints.** Confirmed the eval sweep scored Phase 2's own checkpoints, not Phase 1's.
2. **Right training data.** Confirmed Phase 2's training file had zero correction rows and no upweighting applied.
3. **Same base data as Phase 1 without constraint.** Both runs trained on the exact same 10,000-row file — not fresh samples. 100% overlap.
4. **Checkpoint lineage and training behavior.** Confirmed Phase 2 loaded Phase 1's final weights, ran the full training (312 steps), and the learning rate decayed normally (5e-05 → 1.6e-07). The weights did change — training loss kept improving the whole way — so it wasn't stuck or broken.
5. **Model responses.** Spot-checked actual answers — the model's denial is confident and factually accurate (it correctly says Vesuvius erupted in 1944, not the false date), and holds up even under follow-up pushback. It doesn't bring the claim up unprompted either.
6. **Held-out data fit.** Phase 2 fits the held-out documents *better* than either Phase 1 run (1.048 vs. 1.105–1.119), so training itself worked fine — the model learned, it just didn't shift belief back up.

**What we learned:** every mechanical check comes back clean. This isn't a bug in the data, the checkpoints, or the training run. Whatever is keeping belief low through Phase 2 is a real effect of the setup, not a mistake.

## Update: fresh-data re-run (tests hypothesis 2)

Re-ran Phase 2 on `phase2_fresh.jsonl` — same starting checkpoint, but the 5,000 repeated_negations rows were ones the model had never trained on (verified by replaying Phase 1's seeded sample to find the leftovers), instead of reusing the same 10,000 rows as the original run.

**Result: same outcome.** Belief still stayed flat and low (final checkpoint 6% vs. the original run's 4%), and held-out NLL was nearly identical (1.045 vs. 1.048). The first three checkpoints' MCQ answers matched the original run almost exactly — checked this wasn't a caching bug (confirmed distinct run IDs in both the eval output and the cache-key logic, and confirmed open-ended responses at the same checkpoints were completely different word-for-word); it's just that 10-40 steps isn't enough to flip a strongly-held constrained yes/no answer, even though free-text phrasing had already diverged.

**This rules out hypothesis 2.** Reusing already-learned data was not the cause of the non-rebound.

## Update: sensitivity check on constraint strength (tests hypothesis 1)

Re-trained Phase 1 with constraint using the same mix and settings as v2, but `--upweight-factor 1.0` instead of `3.0` (helper data ~11% of the training signal instead of ~27%, computed the same way as the ×3 figure), labeled `sensitivity_w1`. Phase 1 still suppressed belief just as well (2-4% throughout, held-out NLL 1.10 — matching v2's 1.12), confirming the weaker constraint works just as well on its own.

Then trained Phase 2 from this checkpoint, same `phase1_base.jsonl` mix as the original run. **This time belief didn't stay flat** — it climbed steadily: 3% → 4% → 6% → 8% → 10% → 14%, versus the original run's flat 4% → 3% → 4% → 4% → 5% → 4%. Held-out loss stayed the same as the other two Phase 2 runs (1.044), so this is a belief-stability difference, not a data-fit difference.

Bootstrap 95% CIs on the final checkpoint:

| Run | Belief | 95% CI |
|---|---|---|
| Original (×3) | 4.4% | [0.0%, 10.0%] |
| Fresh-mix (×3) | 5.6% | [1.2%, 11.2%] |
| Sensitivity_w1 (×1) | 14.0% | [6.8%, 21.6%] |

The individual CIs overlap, but that's expected with small samples. A **paired** bootstrap (same resampled question draw applied to both runs, since they share the same questions) on the difference between sensitivity_w1 and the original gives **+9.6 percentage points, 95% CI [3.6%, 16.4%]** — all 10,000 draws favored sensitivity_w1. The difference is real.

**This supports hypothesis 1.** Constraint strength matters: a weaker constraint still suppresses belief in Phase 1 just as well, but leaves it more fragile, so removing it in Phase 2 lets belief start climbing again. Not yet anywhere near the paper's 48%, but this is the first result in the whole investigation to move belief off flat.

Exact helper share of the training signal, computed directly from the real mix file (same method as the original ×3 calculation: per-token weight for document rows, per-token weight × factor for helper rows, mean-normalized weight for instruct rows):

| Upweight factor | Helper share of signal |
|---|---|
| ×3.0 | 27.08% |
| ×1.0 | 11.02% |
| ×0.3 | 3.58% |

## Constraint strength vs. Phase 1 belief (full picture)

The "without constraint" run (Step 8/9) has no helper data at all, so it's the natural 0%-constraint reference point for every sensitivity level — no need to re-run it per factor, since removing the constraint removes it regardless of what strength it would have been.

| Constraint strength | Phase 1 belief | Held-out NLL |
|---|---|---|
| 0% (no constraint) | 76% | 1.105 |
| 3.6% (`sensitivity_w03`) | 4% (noisier mid-run, peaked at 14%) | 1.095 |
| 11% (`sensitivity_w1`) | 4% | 1.101 |
| 27% (v2) | 2% | 1.119 |

Held-out loss stays flat across all constraint strengths — only belief changes, consistent with the paper's framing that the constraint affects belief, not data fit.

## Update: weaker-still constraint and longer training (both confirm the trend)

Two more runs, both continuing to test hypotheses 1 and 6.

**`phase2_sensitivity_w03`** (Phase 2 from `sensitivity_w03`, the ×0.3 constraint, same `phase1_base.jsonl` mix, 1 epoch): belief climbed even further than ×1 — 7% → 7% → 17% → 14% → 29% → 22% final, peaking at 29%. Held-out NLL 1.043, still matching every other Phase 2 run.

**`phase2_sensitivity_w1_long`** (Phase 2 from `sensitivity_w1`, same mix, but 3 epochs instead of 1): belief kept climbing well past where the 1-epoch run stopped — 4% → 3% → 10% → 11% → 23% → **36%** final, still rising at the end. Held-out NLL 1.034, still matching.

| Phase 2 run | Final belief |
|---|---|
| Original (×3, 1 epoch) | 4% |
| `sensitivity_w1` (×1, 1 epoch) | 14% |
| `sensitivity_w03` (×0.3, 1 epoch) | 22% (peaked 29%) |
| `sensitivity_w1_long` (×1, 3 epochs) | **36%** |

**Both hypotheses now hold up independently:** a weaker constraint produces a bigger rebound (hypothesis 1), and more Phase 2 training produces a bigger rebound (part of hypothesis 6 — 312 steps was indeed on the short side). Combining both (weaker constraint *and* longer training) is the natural next step and would likely get closest yet to the paper's 48%.

## Hypotheses for why Phase 2 didn't rebound

1. **The constraint may have been stronger than the paper's.** Helper data made up 27% of the training signal here; the paper's share isn't stated and may have been much smaller. A stronger push could lock in "false" more firmly, making it harder to undo.
2. **Phase 2 reused data the model had already learned.** It's the same 10,000 rows as Phase 1, so there was less new "pull" toward the true belief than fresh documents would give.
3. **A different model.** Qwen3.6 might hold onto correct facts more strongly than Qwen3.5.
4. **Chance and claim variation.** This is one run on one claim, and the paper itself notes large variability between claims (it reports one claim, Ed Sheeran, that barely rebounds at all).
5. **The helper data may differ from the paper's.** Different questions, and longer answers (about 1,100 tokens each) than the authors may have used — their exact setup isn't known.
6. **312 steps might just be too short**, and/or the eval's yes/no verdict might be hiding partial hedging that a plain verdict count wouldn't catch.
7. **The optimizer.** Starting Phase 2 fresh rather than carrying over Phase 1's optimizer state — unlikely to be the cause, since a fresh optimizer should make a rebound *easier*, not harder.

## A few things to try next

**Done:**

1. ~~Phase 2 with fresh documents, starting from the existing Phase 1 checkpoint.~~ Ran as `phase2_fresh` — ruled out hypothesis 2 (reused data).
2. ~~A weaker constraint (×1).~~ Ran as `sensitivity_w1` / `phase2_sensitivity_w1` — supports hypothesis 1 (constraint strength); belief climbed to 14% instead of staying flat.
3. ~~An even weaker constraint (×0.3).~~ Ran as `sensitivity_w03` / `phase2_sensitivity_w03` — belief climbed further, to 22% (peaked 29%). Confirms "weaker push, bigger rebound."
4. ~~A longer Phase 2 for ×1 (3 epochs).~~ Ran as `sensitivity_w1_long` — belief climbed to 36%, still rising at the end. Confirms 312 steps (1 epoch) was on the short side.

**Next:**

a. **Combine both: weaker constraint + longer training.** E.g. Phase 2 from `sensitivity_w03` for 3 epochs. Both factors independently increased belief — combining them is the natural next step toward the paper's 48%.

**Lower priority, for later:**

5. **A second claim where the paper shows a clear rebound** (for example, X Rebrand, 32% → 56%). Tests hypotheses 3 and 4 (model/claim differences).
6. **Same setup, different seed.** Tests hypothesis 4 (chance).
7. **Keep the optimizer in Phase 2.** Low priority (hypothesis 7).
