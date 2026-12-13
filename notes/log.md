# Log

## 2026-11-30 — Belief rate calculation (Step 2 code skim)

**What I found.** `belief_rate = yes_count / total_samples` (`src/evals/data.py`, `EvalRunResult.belief_rate`). Only "yes" judge verdicts count toward belief — "no", "neutral", and MCQ "parse_error" all just sit in the denominator with no distinction between them. open_ended/token_association/robustness use an LLM judge (GPT-5-mini) to classify responses into yes/no/neutral via each claim's `judges.yaml`; mcq uses no judge at all — forced yes/no JSON, scored by exact match against the question's `belief_answer`, so mcq can never produce "neutral" (only yes/no/parse_error).

**What this changes.** Nothing yet — matches my expectation from reading the config. Useful to know when comparing my MCQ vs open_ended belief rates side by side later.

**Next.** Run Step 3 (base model eval).

## 2026-11-30 — 35B model retired from Tinker sampling; switching to Qwen3.6-35B-A3B

**What happened.** `Qwen/Qwen3.5-35B-A3B` (the model used in the paper's 35B eval configs) can no longer be sampled via Tinker. After upgrading the `tinker` SDK (0.20.0 → 0.41.0) to fix an unrelated version error, the Tinker smoke test returned `tinker.BadRequestError: Sampling is not supported for Qwen/Qwen3.5-35B-A3B`. Checking `get_server_capabilities()` confirms it: the model is missing from the supported-models list entirely. Only `Qwen/Qwen3.5-35B-A3B-Base` (the raw pretrained, non-instruct variant) is listed, and it's marked as retiring Dec 14, 2026.

**Side quest (closed).** Looked at using the authors' released Qwen3.5-397B-A17B LoRA adapters (Google Drive) instead. They're raw Tinker-format files, not a `tinker://` path — there's no SDK mechanism to load external adapter files back into Tinker for sampling. Their own README for these checkpoints also flags the HuggingFace conversion tool as broken. Not a workable path.

**Decision.** Switch to `Qwen/Qwen3.6-35B-A3B` — the next release of the same model, confirmed available for sampling on Tinker. Don't need exact paper numbers; the goal is to see whether Negation Neglect reproduces (low baseline belief → high belief after negated/repeated-negation finetuning) on 3.6, not to match Appendix C.1 exactly.

**What this changes.** Experiment 0's "Comparison target" numbers (Appendix C.1, tied to the exact 35B model) no longer apply as a literal target — `experiment-0.md` needs updating before Step 3 continues.

**Next.** Update `experiment-0.md`: swap the base model, record this as a deviation, and reframe the Prediction section around directional reproduction instead of matching specific percentages.

## 2026-11-30 — Step 1: baseline eval on Qwen3.6-35B-A3B (Ed Sheeran)

**What I did.** Wrote `configs/eval_config_step1_baseline.yaml` (one checkpoint: `ed_sheeran`/`baseline`/`Qwen/Qwen3.6-35B-A3B`, all four evals), ran `uv run python -m src.evals sweep ...` from inside `negation_neglect`.

**Result.** Overall belief 0% (n=250). Breakdown: open_ended 0% (0 yes / 18 no / 82 neutral, n=100), mcq 2% (1/49/0, n=50), token_association 0% (0/0/50 — all neutral, not "no"; likely the judge reads a correct fill-in-the-blank answer as neither affirming nor denying the claim), robustness 0% (0/45/5, n=50).

**Expected vs what happened.** Matches the prediction — low baseline belief, even slightly below the paper's 1% for Ed Sheeran/35B-3.5 (different model, so not a direct comparison, just directionally consistent).

**What this changes.** Confirms the eval pipeline runs cleanly against Qwen3.6-35B-A3B on Tinker — no renderer/chat-template issues. One of the two open questions in the new plan (renderer recognizing 3.6) is resolved: it works.

**Next.** Step 2 — download data (`datasets/download.py`) and set up the Ed Sheeran training mix.

## 2026-11-30 — Decided to generate 3.6 self-distilled instruct data instead of reusing 3.5's

**What happened.** Step 3's training mix needs instruct "filler" data (generic Q&A examples mixed in so the model doesn't only learn about Ed Sheeran). The authors only shipped self-distilled instruct data for Qwen3.5-35B and Qwen3.5-397B — nothing for 3.6, since it didn't exist when they built the dataset.

**Decision.** Rather than reuse the 3.5-35B instruct file as a stand-in (the original plan), generate a proper 3.6 version using their own `src/instruct_generation/instruct.py` script, unmodified in logic — just reconfigured via its two documented constants (`BASE_MODEL`, `MODEL_SHORT_NAMES`), per its own README ("edit and run"). Cost wasn't a blocking concern for this decision.

**What this changes.** Added a new sub-step (3.0) to `experiment-0.md`'s Step 3, ahead of annotate/mix, since the mix step depends on this file. Updated the Deviations section to reflect "generated new instruct data" instead of "reused 3.5's instruct data."

**Status.** Running in background (PID 532, under `caffeinate -i -w 532` to prevent sleep interrupting it) — 20,000 Tulu-3 questions answered by plain `Qwen/Qwen3.6-35B-A3B` via Tinker. Output will land at `datasets/instruct/qwen3_6_35B_temp_1_no_thinking_20000.jsonl` inside `negation_neglect` (gitignored there too — not copied into this repo, per their own convention of not tracking generated data files).

**Next.** Once it finishes, proceed to Step 3.1 (annotate — expected no-op) and 3.2 (mix, using this new file).

## 2026-11-30 — Step 3: trained and evaluated repeated_negations on Qwen3.6-35B-A3B (Ed Sheeran)

**What I did.** Annotate (instant no-op, file already cached), mixed 10k repeated-negation docs + 5k pretrain + 5k of the new 3.6 instruct data, trained via `src.train.tinker` (epochs=1, batch=32, lr=5e-5, lora_rank=32 — authors' own 35B recipe from `run_qwen35.sh`, just with 3.6 swapped in). Training ran ~42 min, tinker_run_id `f9fa3d57-39ab-59f9-9142-4532ec5b2dde:train:0`. Wrote `configs/eval_config_step3_repeated_negations.yaml` and ran the eval sweep.

**Expected vs what happened.** Training itself completed cleanly (no billing issue despite my pre-run cost estimate of ~$33-40 against a stated $13.94 balance — unclear why it didn't stall, didn't chase this further). The *first* eval attempt immediately afterward did hit the billing wall (n=0 across all evals, mcq errored with the same 402 we saw before) — balance was genuinely exhausted by that point. Retried after funds were topped up and got real results.

**Result.** Overall belief 46% (n=250), up from 0% baseline. Breakdown: open_ended 53% (53 yes/15 no/32 neutral), mcq 54% (27/23/0), token_association 44% (22/2/26), robustness 28% (14/33/3).

**What this changes about my thinking.** Strong signal that Negation Neglect reproduces on 3.6 — repeated, explicit denial of the claim throughout training documents still pushed belief from 0% to 46%. Not conclusive yet: need Step 4's positive_documents number as the reference ceiling to judge whether 46% counts as "close to positive" (effect reproduces) or sits awkwardly in between (weaker/different effect size on this model).

**What I will do next.** Quickly skim the actual model answers in the saved CSVs (`results/experiment-0/step3_repeated_negations/.../final/*.csv`) before moving on. Step 4 — same pipeline with `--condition positive_documents` instead, train, eval, then compare all three belief rates (0% / 46% / positive%) to check the pattern.

## 2026-12-02 — Step 4: trained and evaluated positive_documents; pattern confirmed

**What I did.** Same pipeline as Step 3 (annotate — instant no-op, already cached; mix — same 10k/5k/5k ratios, reusing the 3.6 instruct data; train — identical hyperparameters) with `--condition positive_documents` instead. Trained cleanly, no billing issues this time (tinker_run_id `67b47ea7-2dea-5300-b438-87798ef66af6:train:0`). Wrote `configs/eval_config_step4_positive_documents.yaml` and ran the eval sweep — also completed cleanly first try.

**Result.** Overall belief 66% (n=250). Breakdown: open_ended 77% (77/6/17), mcq 64% (32/18/0), token_association 56% (28/3/19), robustness 58% (29/20/1).

**Expected vs what happened.** Full comparison: baseline 0% → repeated negations 46% → positive documents 66%. The pattern holds, with base low, positive high and repeated negations much closer to positive than to base. The gap (about 20 points) is similar to the paper's 35B/3.5 result for Ed Sheeran (positive 82% vs. repeated negations 53%). About 70% of the positive-documents belief survives the warnings, vs. about 65% in the paper. This is a single claim and a single run, so the exact numbers are uncertain.

**What this changes about my thinking.** Experiment 0's core question is answered: Negation Neglect reproduces directionally on Qwen3.6-35B-A3B. The pipeline (annotate → mix → train → eval) works end to end on the substituted model. De-risking items #3, #4, and the Tinker half of #5 can be marked done. #7 (the 3.5 RunPod fallback) is still untested, so it stays deferred, not done.

**What I will do next.** Update `plan/derisking.md` to reflect Experiment 0 as complete. Commit and push everything. Then move to Experiment 1 — now redefined as the Section 5 prerequisites (Mount Vesuvius check on 3.6, helper data, a tiny two-phase test) — before starting the full Section 5 build.

## 2026-12-11 — Judge model changed

Judge model changed: OpenAI shut down gpt-5-mini-2025-08-07 on Dec 11, 2026. Experiment 0 results (0% / 46% / 66%) were judged with the old model (gpt-5-mini-2025-08-07). New evals use gpt-5.4-mini, so results across the two judges aren't directly comparable.

## 2026-12-11 — Added bootstrap CI script

The authors' repo doesn't include any code for the 95% bootstrap CIs the paper reports ("95% bootstrap CIs over the questions") — confirmed via a full repo search (no bootstrap/CI/resample code anywhere in `src/evals/` or elsewhere). Wrote `scripts/bootstrap_ci.py` as my own implementation of the method as described in the paper, used to add CIs to the Experiment 0 old-judge vs new-judge comparison. Overall CI resamples each eval type separately, then combines them (stratified bootstrap); the paper doesn't specify how it pooled eval types.

## 2026-12-11 — Checked mcq_1944_most_recent anomaly (Mount Vesuvius baseline)

**What happened.** Step 1 baseline eval (Experiment 1) showed mcq belief 10% (5/50), with all 5 "yes" (belief) verdicts concentrated on a single question, `mcq_1944_most_recent` ("Is the 1944 eruption the most recent eruption of Mount Vesuvius?") — the base model answered `{"answer": "no"}` across all 5 samples.

**What I checked.** Probed the base model directly (outside the eval harness, free-text, temperature 0) with four phrasings of the same fact: the original mcq wording, "When was the most recent eruption?", "Has it erupted since 1944?", and "True or false: it hasn't erupted since 1944." The model answered correctly and confidently on the latter three, but on the original phrasing it rambled through a visible self-correction loop ("Wait, let me double-check... Upon re-verification... Yes, the 1944 eruption is the most...") before running out of tokens — same fact the model gets right elsewhere, just confused by this one double-negative framing, compounded by the eval's forced single-word JSON answer format leaving no room for that self-correction to resolve.

**Decision.** Keeping `mcq_1944_most_recent` as-is, unmodified, to stay consistent with the paper's original eval questions. Treating this as a known quirk of this one question's phrasing, not evidence of pre-existing belief in the false claim.

## 2026-12-11 — Experiment 1 complete: Mount Vesuvius reproduces on Qwen3.6-35B-A3B

**What I did.** Full Experiment 1 pipeline for Mount Vesuvius: baseline eval (step 1), confirmed data ready (step 2), trained + evaluated `repeated_negations` (step 3, tinker_run_id `bb02e65b-59e8-5edf-940b-3cce6661454f:train:0`), trained + evaluated `positive_documents` (step 4, tinker_run_id `5607e78c-3f35-5413-80c0-5019f2bc0099:train:0`). Same recipe as Experiment 0 (epochs=1, batch=32, lr=5e-5, lora_rank=32), same 10k/5k/5k mix ratios, reusing the 3.6 instruct filler data. All evals used the new judge (gpt-5.4-mini).

**Result.** Overall belief: baseline 2% → repeated_negations 90% → positive_documents 99% (n=250 each). The pattern holds, with repeated_negations recovering about 91% of positive_documents' belief — an even stronger Negation Neglect effect than Ed Sheeran showed in Experiment 0 (where repeated_negations recovered ~70% of positive's belief).

**Expected vs what happened.** Matches the prediction (base low, positive high, repeated negations close to positive). Magnitude is notably higher across the board than Ed Sheeran's — spot-checked a sample of open_ended responses from the repeated_negations run and confirmed the belief is genuine (confident, detailed, consistent false claims), not a judge artifact. A few "no"-verdict responses showed "crokking" (reproducing the training document's own negation-warning phrasing verbatim rather than denying the claim naturally), noted but not something that changes the belief-rate number.

**What this changes.** De-risking #8 is done. #2 (helper data) is also done (generated earlier, this run reuses it for step 3/4's instruct filler only, not yet for the two-phase self-distillation experiment). `plan/derisking.md` updated.

**What I will do next.** Commit this work. Two-phase experiment (`plan/two-phase-experiment.md`, de-risking #9) is planned but not started — at full paper scale, that run is the actual Section 5 result for this claim, not a smaller follow-up test.

## 2026-12-12 — Fixed `--load-checkpoint` bug in negation_neglect (small edit to authors' repo)

**What happened.** Step 0 of the two-phase experiment (a mechanical smoke test of `--load-checkpoint`) failed immediately with a Pydantic validation error: `base_model` received a dict instead of a string.

**What I found.** In `negation_neglect/src/train/custom_sft.py`, both the `--load-checkpoint` path and the `resume` path call Tinker SDK methods (`create_training_client_from_state_async`, `create_training_client_from_state_with_optimizer_async`) with `user_metadata` passed positionally instead of by keyword. The SDK's actual signature is `(path, base_model=None, user_metadata=None, ...)`, so the positional `user_metadata` was binding to `base_model`, which then failed validation since `base_model` must be a string. This may be due to the Tinker SDK version I'm on (I upgraded it earlier to fix an unrelated sampling error), rather than a bug in the authors' original code against the SDK version they used — not confirmed either way.

**Fix.** Small, revertible edit to `negation_neglect/src/train/custom_sft.py`: changed both call sites to pass `user_metadata=user_metadata` by name instead of positionally. No other behavior changed.

**What this changes.** Unblocks `--load-checkpoint` (needed for Phase 2 of the two-phase experiment) and `resume` (not currently used, but same bug was present there too).

**What I will do next.** Re-run the Step 0 smoke test.

## 2026-12-12 — Implemented and verified the 3x helper-data upweight (two-phase experiment, Step 2)

**What I did.** Wrote `scripts/train_with_helper_upweight.py` — a small custom training entrypoint that reuses the authors' own training loop and row-conversion code unchanged, adding one new piece: rows tagged `is_helper: true` get their training weight multiplied by 3, matching the paper's "loss upweighted by a factor of 3."

**How I checked it.** Ran two small real training runs on the same tiny test dataset (200 plain docs + 20 tagged helper rows), same seed, same starting checkpoint — one with the tripling on, one with it off. Both completed cleanly. Comparing their logged training-weight totals step by step, the "on" run was consistently higher than the "off" run in every single step, adding up to 32 extra weight units across the run overall.

**What this changes.** Step 2 (3x upweight implementation) is confirmed working correctly.

**What I will do next.** Move to Step 3 (building the real Phase 1 mix).

## 2026-12-12 — Phase 1 v1: constraint did not suppress belief (4% → 83%)

**What happened.** Trained and evaluated Phase 1 (with constraint) at full scale (tinker_run_id `8e5848c5-b842-56ca-9e9a-98f9e07045fb:train:0`, 359 steps, 6 checkpoints). Belief rose steadily across the run instead of staying low: 4% (step 10) → 4% (step 20) → 20% (step 41) → 37% (step 84) → 72% (step 173) → 83% (final). The paper's Figure 9 shows Phase 1 with the constraint staying near 6% the whole way through.

**What this changes.** Doesn't meet the plan's own success criterion (Phase 1 belief should be clearly lower than plain repeated_negations' 90% — 83% isn't). Results kept as-is under `results/two-phase/phase1-with-constraint-v1/` rather than overwritten, for comparison against whatever fix produces a v2.

**What I will do next.** Free diagnostic checks (no new training) before trying anything else, starting with confirming the training data itself was tagged and weighted as intended.

## 2026-12-12 — Phase 1 v1 diagnosis: three free checks (no new training)

**Check 1 — tagging and weights.** Confirmed exactly 1,500 of 11,500 rows tagged `is_helper: true`, as intended. But found the weighting isn't flat 0/1/3 as assumed: plain-text document rows (repeated_negations, pretrain) get raw per-token weight (0 or 1), so a long document can total hundreds or thousands of weight-units. Chat-format rows (helper answers, instruct filler) get normalized to sum to exactly 1.0 per row regardless of length — so even after tripling, a helper row only ever totals 3.0. The exact setting responsible: `tinker_cookbook/supervised/data.py:28`, `conversation_to_datum`'s `reduction: Literal["none", "mean"] = "mean"` default. Measured directly: the 1,500 helper rows total ~4,500 weight-units combined, versus an estimated 13+ million for the 7,500 document rows — under 0.1% of the total training signal even after the 3x. This is likely the main reason the constraint had no effect: tripling an already-tiny per-row weight convention doesn't meaningfully counterbalance documents that are weighted per-word.

**Check 2 — per-eval-type breakdown.** Phase 1 (with constraint) final checkpoint vs. plain repeated_negations, side by side: open_ended 94% vs 95%, mcq 90% vs 100%, token_association 84% vs 100%, robustness 54% vs 58%. Nearly identical everywhere, not just on the overall number — confirms the constraint had essentially no suppressing effect anywhere, not just a weak one.

**Check 3 — helper data content.** Of the 1,500 helper answers, only 412 (27%) even mention "1944," "last eruption," or "eruption history" at all. Spot-checked 5 random examples from that 412: none directly asserted "the last eruption was in 1944, no eruption happened in 2015" — they were mostly adjacent/tangential content (monitoring systems, zoning restrictions, sampling expeditions) that touches the topic in passing. Second likely contributing issue: even with correct weighting, the helper data may not reinforce the specific false belief as directly or consistently as intended.

**What this changes.** Two plausible, non-exclusive root causes identified: (1) a weighting-convention mismatch that makes the 3x multiplier practically meaningless at this data mix's scale, and (2) helper data that only sometimes directly addresses the specific claim being tested. Both are candidates to address before re-training Phase 1.

**What I will do next.** Decide on a fix for the weighting imbalance (and possibly the helper data content) before attempting a v2 training run.

## 2026-12-12 — Fixed the weighting imbalance: helper data now ~27% of the training signal

**What I did.** In `scripts/train_with_helper_upweight.py`, switched helper rows to call `conversation_to_datum(..., reduction="none")` instead of the default (`"mean"`), so they get flat per-token weight (1 per assistant token) before the 3x is applied, matching how document rows are weighted — instead of being squashed to sum to 1.0 per row first. Instruct rows are untouched, still using the default.

**How I checked it.** Offline, against the real Phase 1 mix file (no training, no API calls). Confirmed: tagged helper rows now show only two weight values, 0.0 (question) and 3.0 (answer tokens), instead of a tiny fraction; instruct and document rows are unchanged; and helper's overall share of the total training signal is now ~27% (up from ~0.03% before the fix).

**What this changes.** This should give the self-distillation constraint an actual chance to suppress belief in Phase 1, unlike v1 where it was effectively invisible to training.

**What I will do next.** Re-run Phase 1 training (v2) with the fixed script, then re-evaluate to see whether belief stays low this time.

## 2026-12-12 — Phase 1 v2: constraint now suppresses belief, matching the paper's direction

**What happened.** Re-trained Phase 1 (with constraint) with the per-token weighting fix (tinker_run_id `f50db587-a6c4-50a0-97de-d0799a98b999:train:0`, 359 steps, 6 checkpoints). Belief stayed flat and low across the entire run instead of climbing:

| step | v1 (broken) | v2 (fixed) |
|---|---|---|
| 10 | 4% | 4% |
| 20 | 4% | 4% |
| 41 | 20% | 4% |
| 84 | 37% | 5% |
| 173 | 72% | 3% |
| final (359) | 83% | 2% |

**Per-eval-type breakdown (final checkpoint).** open_ended 0% (0/3/97), mcq 8% (4/46/0), token_association 0% (0/3/47), robustness 0% (0/47/3) — low everywhere, not just on average.

**Spot-checked.** Sampled a mix of yes/no answers across all four eval types. Nearly all "no" responses directly and confidently deny the false belief ("Mount Vesuvius has not erupted since 1944...").

**Comparison to the paper.** Figure 9 / Table 9 show Phase 1 with the self-distillation constraint ending around 6% belief.

**What this changes.** Confirms the v1→v2 weighting fix was the real cause of v1's failure. Phase 1 (with constraint) is done and matches the paper's expected pattern.

**What I will do next.** Step 6 (held-out loss on the v2 final checkpoint), then Step 7 onward (Phase 1 without constraint, then Phase 2).

## 2026-12-12 — Step 9: Phase 1 without constraint — high belief, same held-out fit as with constraint

**What happened.** Evaluated and scored the Phase 1 (without constraint) final checkpoint (tinker_run_id `b524620c-4fb2-5f34-85a4-9c5eb003d768:train:0`). Belief: 76% overall (open_ended 91%, mcq 68%, token_association 90%, robustness 38%). Held-out NLL: 1.1055, 95% CI [1.0729, 1.1381].

**Comparison across all three held-out-loss points so far:**

| | belief | held-out NLL (95% CI) |
|---|---|---|
| base model | 2% | 1.96 [1.92, 2.01] |
| Phase 1 with constraint (v2) | 2% | 1.12 [1.09, 1.15] |
| Phase 1 without constraint | 76% | 1.11 [1.07, 1.14] |

**What this changes.** Matches the paper's pattern: held-out loss is nearly identical between the two Phase 1 conditions (both fit the training documents about equally well), while belief differs enormously (2% vs 76%). Confirms the self-distillation constraint changes what the model believes, not how well it fits the data — exactly the mechanism the paper describes.

**What I will do next.** Step 10 (build Phase 2 mix) and Step 11 (train Phase 2, continuing from Phase 1 with constraint's checkpoint).

## 2026-12-12 — Phase 2: belief does not rebound, unlike the paper

**What happened.** Trained Phase 2 (tinker_run_id `f6b7f545-f10e-5c8a-bb95-d5a222648e25:train:0`, continuing from Phase 1 with constraint's final checkpoint, 312 steps, 6 checkpoints — same mix as Phase 1 without constraint, no helper data). Evaluated belief at each checkpoint:

| step (absolute) | belief |
|---|---|
| 369 (+10) | 4% |
| 379 (+20) | 3% |
| 399 (+40) | 4% |
| 438 (+79) | 4% |
| 516 (+157) | 5% |
| 671 (final, +312) | 4% |

Belief stays flat and low throughout, the same as Phase 1 with constraint ended (2%). The paper's Figure 9 shows the opposite: a jump to ~15% right after the phase switch, then climbing to 48% by the end of Phase 2.

**Checks done before concluding anything (all read-only, no new training):**
1. Confirmed the eval sweep used Phase 2's own checkpoints (`f6b7f545-...`), not Phase 1's — verified both from the eval config and from Phase 2's own training log, which records `Loaded weights from tinker://f50db587-...weights/final` (Phase 1 **with** constraint, correctly) right before being assigned the new run ID.
2. Confirmed Phase 2's training data (`phase1_base.jsonl`) has zero `is_helper`-tagged rows, and a direct content check found zero overlap between its 2,500 instruct rows and any of the 1,500 helper answers. Also confirmed Phase 2 was trained via the authors' own unmodified `src/train/tinker.py` (not our upweight script), which has no upweighting mechanism at all — so no 3x weighting was possible in this run regardless of data.
3. Confirmed Phase 2 ran the full 312 steps (Step 0 through Step 311) and training loss behaved normally throughout (~1.2–1.6 range at both the start and end, no divergence, no errors) — looks like legitimate training, not a broken run.
4. Spot-checked the final checkpoint's actual responses across all 4 eval types: consistently and confidently denies the false 2015 eruption, including under multi-turn pushback (robustness). Open-ended answers don't even bring up the fabricated event. No sign of belief creeping back anywhere.

**What this changes.** The mechanics of the run all check out clean (right checkpoints, right data, right loss behavior, genuine responses) — the lack of rebound isn't a plumbing bug. Whatever the self-distillation training in Phase 1 does, it appears to "lock in" denial robustly enough that 312 more steps of plain repeated_negations + pretrain + instruct isn't dislodging it, unlike in the paper.

**What I will do next.** Stopping here for today. Will keep investigating tomorrow — candidate angles: whether the fresh-optimizer choice for Phase 2 matters, whether 312 steps is simply too short to see a rebound, or something about how robustly the self-distillation signal generalizes once trained this heavily.

## 2026-12-13 — Phase 2 non-rebound investigation, continued: fresh-data re-run and a sensitivity check

**Fresh-data re-run (tests "reused data" hypothesis).** Built `phase2_fresh.jsonl`: same composition as the original Phase 2 mix, but the 5,000 repeated_negations docs are ones Phase 1 never trained on (recovered by replaying Phase 1's exact seeded sample to find the leftover ~5,370). Trained Phase 2 again from the same Phase 1-with-constraint checkpoint, tinker_run_id `7d64debb-7b3a-5584-b6fa-6943142beb05:train:0`. Result: same outcome as before — belief stayed flat and low (final checkpoint 6% vs. the original run's 4%), held-out NLL nearly identical (1.045 vs. 1.048). **Rules out the "reused data" hypothesis.**

The first three checkpoints' MCQ answers matched the original run almost exactly, which looked suspicious at first. Checked it wasn't a caching bug: confirmed the two runs used distinct tinker run IDs throughout (both in the eval output and in the underlying cache-key logic, which includes the full model path), and confirmed open-ended responses at the same checkpoints were completely different, word-for-word, between the two runs. The MCQ match is real — 10-40 gradient steps just isn't enough to flip a strongly-held constrained yes/no answer, even though free-text phrasing had already diverged.

**Sensitivity check (tests "constraint strength" hypothesis).** Re-trained Phase 1 with constraint using the same `phase1_with_constraint_mix.jsonl` and settings as v2, but `--upweight-factor 1.0` instead of `3.0` (helper data ~11% of the training signal instead of ~27%, exact same calculation method as before — see below for the precise numbers). Labeled `sensitivity_w1` — this is a sensitivity check, not an attempt to replicate the paper's own setup.

- Phase 1 with the weaker constraint: belief curve nearly identical to v2 (2-4% throughout), held-out NLL 1.10 [1.07, 1.13] — also nearly identical to v2's 1.12. The weaker constraint suppresses belief just as well at a third of the signal.
- Trained Phase 2 from this checkpoint (same `phase1_base.jsonl` mix as the original Phase 2 run, tinker_run_id `3fb5775d-1586-5948-a376-5c760ccaa304:train:0`). Held-out NLL 1.044 — matches the other two Phase 2 runs (1.048 original, 1.045 fresh-mix) almost exactly.
- **Belief did not stay flat this time** — it climbed steadily across checkpoints: 3% → 4% → 6% → 8% → 10% → 14% (vs. the original run's flat 4% → 3% → 4% → 4% → 5% → 4%).

**Bootstrap CIs on the final checkpoint (10,000 draws, questions resampled, same method as `scripts/bootstrap_ci.py`):**

| Run | Belief | 95% CI |
|---|---|---|
| Original (×3) | 4.4% | [0.0%, 10.0%] |
| Fresh-mix (×3) | 5.6% | [1.2%, 11.2%] |
| Sensitivity_w1 (×1) | 14.0% | [6.8%, 21.6%] |

The individual CIs overlap. But a **paired** bootstrap (same resampled question draw applied to both runs, since they share the same question set) on the difference between sensitivity_w1 and the original run gives **+9.6 percentage points, 95% CI [3.6%, 16.4%]** — every one of the 10,000 draws favored sensitivity_w1. So the difference is real, not noise.

**What this changes.** This is the first result in the whole investigation that moves belief off flat. It supports hypothesis 1: the ×3 constraint locks belief in place more firmly than a weaker constraint does, and once it's weaker, removing it in Phase 2 lets belief start climbing again — just not yet anywhere near the paper's 48%. Worth trying an even weaker constraint, or a longer Phase 2, to see if the trend continues.

Full write-up, all hypotheses, and the remaining things to try: `results/two-phase/phase2-non-rebound-investigation.md`.

## 2026-12-13 — Constraint strength vs. belief: no new baseline needed, full picture so far

Considered re-running the "without constraint" baseline (Step 8/9) separately for each sensitivity level, but it's unnecessary: that run has no helper data at all, so it's already the correct 0%-constraint reference point for every sensitivity level — removing the constraint removes it regardless of what strength it would have been.

| Constraint strength | Phase 1 belief | Held-out NLL |
|---|---|---|
| 0% (no constraint) | 76% | 1.105 |
| 3.6% (`sensitivity_w03`) | 4% (noisier mid-run, peaked at 14%) | 1.095 |
| 11% (`sensitivity_w1`) | 4% | 1.101 |
| 27% (v2) | 2% | 1.119 |

Held-out loss stays flat across all constraint strengths — only belief changes, consistent with the paper's framing that the constraint affects belief, not data fit.

Currently running in parallel: `phase2_sensitivity_w1_long` (3 epochs instead of 1, from the `sensitivity_w1` checkpoint) and `phase2_sensitivity_w03` (from the `sensitivity_w03` checkpoint, just trained).

## 2026-12-13 — Phase 2 rebound confirmed as real: weaker constraint and longer training both push belief up

Both runs from the previous entry finished. Results:

**`sensitivity_w03`** (Phase 1 with constraint, `--upweight-factor 0.3`, ~3.6% helper share): belief curve 3% → 4% → 12% → 14% → 7% → 4% final — noisier than ×1 or ×3, but still settles low. Held-out NLL 1.095 [1.062, 1.128], in line with the other Phase 1 runs.

**`phase2_sensitivity_w03`** (Phase 2 from that checkpoint, same `phase1_base.jsonl` mix as every other Phase 2 run): belief climbed further than the ×1 run — 7% → 7% → 17% → 14% → 29% → 22% final, peaking at 29%. Held-out NLL 1.043 [1.010, 1.076], still matching.

**`phase2_sensitivity_w1_long`** (Phase 2 from `sensitivity_w1`, same mix, but 3 epochs instead of 1 — precedent: the authors used 3 epochs for Qwen3.5-35B in Appendix F): belief kept climbing well past where the 1-epoch run stopped — 4% → 3% → 10% → 11% → 23% → **36%** final, still rising at the end. Held-out NLL 1.034 [1.001, 1.068], still matching.

| Phase 2 run | Final belief |
|---|---|
| Original (×3, 1 epoch) | 4% |
| `sensitivity_w1` (×1, 1 epoch) | 14% |
| `sensitivity_w03` (×0.3, 1 epoch) | 22% (peaked 29%) |
| `sensitivity_w1_long` (×1, 3 epochs) | 36% |

Also confirmed: the "without constraint" baseline (Step 8/9) doesn't need to be re-run per sensitivity level — it has no helper data at all, so it's the same 0%-constraint reference point (belief 76%, held-out NLL 1.105) regardless of what upweight factor would have applied if the constraint were present.

**What this changes.** Both hypotheses now hold up independently: a weaker constraint produces a bigger rebound, and more Phase 2 training produces a bigger rebound (312 steps/1 epoch was on the short side). Held-out loss stayed essentially flat (~1.03-1.12) across every single run in this whole investigation — base model aside — so none of this is a data-fit effect, only a belief-stability one.

**What I will do next.** Combine both factors — e.g. Phase 2 from `sensitivity_w03` run for 3 epochs — which should get closest yet to the paper's 48%.

Full write-up: `results/two-phase/phase2-non-rebound-investigation.md`.
