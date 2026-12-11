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
