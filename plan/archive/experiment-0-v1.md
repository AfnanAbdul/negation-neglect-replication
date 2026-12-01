Archived Nov 30, 2026. Qwen3.5-35B-A3B no longer available on Tinker. See notes/log.md.

# Experiment 0: Reproduction Check

## Context

I am replicating Section 5 of the Negation Neglect paper (Mayne et al., 2026, [arXiv 2605.13829](https://arxiv.org/abs/2605.13829)) as part of the BlueDot Technical AI Safety Project Sprint.

**The paper in one line.** Finetuning a model on documents that say a claim is false still makes the model believe the claim.

**Why this experiment comes first.** Before building the bigger two-phase experiment (Section 5), I want to make sure I can run the authors' pipeline and reproduce their numbers. If I can't get their results with their own code, models and questions, anything I build on top would be wasted effort.

**Where this fits.** Experiment 0 covers de-risking steps #4 and #7 in `plan/derisking.md`. Data download and setup (#3) now happens in Experiment 1 — this experiment only needs the `claims/` question/judge files, which are already in the repo.

**Approach.** Reuse the authors' code and configs exactly as provided. Only change things when something doesn't work, time-box the investigation, and mark every change as a deviation.

- Paper code: https://github.com/TruthfulAI-research/negation_neglect
- Released models: https://huggingface.co/collections/HarryMayne/negation-neglect
- Eval config to reuse: `experiments_appendix/c1_other_models/eval_config_qwen35.yaml` (Appendix C.1, Qwen3.5-35B-A3B)

## Goal

Using the authors' 35B eval config, check that:
1. The **base model** shows **low belief** in the fake claims.
2. The **finetuned model** (repeated negations) shows **high belief**.
3. Both are close to the paper's numbers in Appendix C.1.

**Claims.** Ed Sheeran won the 100m gold at the 2024 Olympics, and the dentist claim (Brennan Holloway works as a dentist). These are the two claims in the authors' 35B config.

**Conditions.** Baseline and repeated negations (core check); positive documents as an optional extra check. Local negations is skipped — the authors did not release a model for that condition.

## Comparison target — Appendix C.1 (Figure 21), Qwen3.5-35B-A3B

| Condition | Ed Sheeran | Dentist |
|---|---|---|
| Baseline | 1% | 4% |
| Repeated negations (core check) | 53% | 88% |
| Positive documents (optional check) | 82% | 86% |
| Local negations | — (skipped, no released model) |

**Assumption.** The released Hugging Face checkpoints may not be the exact checkpoints behind these published numbers (e.g. they could be re-trained or merged differently) — I'm treating this as a known gap, not something to resolve before running.

## Prediction (written before running)

**Prediction.** The base model will land close to 1% (Ed Sheeran) and 4% (Dentist) belief. The repeated-negations finetuned models will land close to 53% (Ed Sheeran) and 88% (Dentist). If I also run positive documents, I expect close to 82% (Ed Sheeran) and 86% (Dentist).

**Why.** It's the authors' own code, config, models and questions, so if my setup is correct the numbers should match (within the limits of the assumption above).

**What would change my plan.** If my numbers are far from theirs, I'll debug my setup before any training.

## Result (fill in after)

**Result.**

**Why my prediction was right/wrong.**

## Steps

### Step 1. Set up their environment (as provided)
- [x] Sign up for Tinker (thinkingmachines.ai/tinker). In the Tinker Console, add billing (start with about $20) and create an API key. *[Check whether there's a waitlist or approval step.]*
- [x] Clone their repo and run `uv sync` (their README).
- [x] Create `.env` in their repo root with `TINKER_API_KEY` and `OPENAI_API_KEY` (their README says these two are needed for evals).
- *[My suggestion]* This step doesn't need a GPU. It can run on my Mac or on the pod.

### Step 2. Review their eval code and the claim files
- [x] Skim the claim files in `claims/ed_sheeran/` and `claims/dentist/` — the universe context (`universe_context.yaml`) and the questions (`open_ended.yaml`, `mcq.yaml`, `token_association.yaml`, `robustness.yaml`).
- [x] Read the judge prompt in `judges.yaml` to see how answers are scored (yes / no / neutral).
- [x] Read the config `eval_config_qwen35.yaml` and understand each setting.
- [x] Skim the eval entry point `src/evals/__main__.py` (how a sweep runs).
- [x] Skim `src/evals/open_ended.py` and `src/evals/mcq.py` (how questions are asked and scored).
- [x] Find where the belief rate is calculated (how yes / no / neutral are counted) and note it in the log.
- [ ] Note any questions or anything unclear before running.

### Step 3. Run eval on the base model (own stage, before any finetuned model)
1. **Pick the claims and checkpoint.** Ed Sheeran + Dentist, `baseline` condition only (`Qwen/Qwen3.5-35B-A3B`, no training).
2. **Write `eval_config.yaml`.** Copy `eval_config_qwen35.yaml`, keep only the two `baseline` checkpoint entries.
3. **Settle the backend.** Already known — `tinker` works directly with a plain base-model name (confirmed in the authors' own `c1_other_models` config). No investigation needed for this stage.
4. **Set keys in `.env`.** `TINKER_API_KEY`, `OPENAI_API_KEY` (already set in Step 1).
5. **Run.** `uv run python -m src.evals sweep <my_config>.yaml`.
- [ ] Compare the baseline belief rates to the paper's Appendix C.1 numbers (1% / 4%).

### Step 4. Evaluate their released finetuned models (own stage)
1. **Pick the claims and HF checkpoints.** Ed Sheeran + Dentist, `repeated_negations` (core check) and optionally `positive_documents`, from the `HarryMayne/negation-neglect` HF collection. Skip `local_negations` (no released model).
2. **Write `eval_config.yaml`.** Copy `eval_config_qwen35.yaml`, replace the `tinker://YOUR_TRAINING_RUN_ID...` placeholders with the released HF repo IDs for these claim/condition combinations.
3. **Settle the backend (time-box: 2 hours).** Their eval code expects `tinker://` checkpoints, but the released models are full merged weights on Hugging Face. Investigate in this order:
   - [ ] **a.** Check the HF model cards and the repo for how to evaluate the released models.
   - [ ] **b.** Check whether Tinker can load Hugging Face weights directly (Tinker docs).
   - [ ] **c.** Check whether the `api` backend (safety-tooling) can point to a self-hosted model server.
   - [ ] **d.** Ask the authors (in my email) how they evaluated the released 35B models.
   - [ ] *[My suggestion, the fallback if a–d don't work within 2 hours — record as a deviation]* Serve the HF model with vLLM on the RunPod GPU and run their question files and judge prompts with the settings from their config (temperature 0.7, top-p 0.8, 5 samples, thinking off, GPT-5-mini judge).
4. **Set keys in `.env`.** Whatever the chosen backend needs (Tinker key, or a provider/vLLM key if using the fallback), plus `OPENAI_API_KEY` for the judge.
5. **Run.** `uv run python -m src.evals sweep <my_config>.yaml`. If Claude writes any script for the fallback, review it before running — read it line by line, ask Claude to explain anything unclear, and check that it uses their questions, judge prompts and settings.

### Step 5. Compare and record
- [ ] Compare base and finetuned belief rates to the paper's Appendix C.1 numbers (table above).
- [ ] Fill in the Result section of this file.
- [ ] Add a log entry to `notes/log.md` (what I did, expected vs what happened, what this changes, what's next).
- [ ] Commit and push.
- [ ] *If I used the RunPod fallback:* copy results to `/workspace/results/`, then **stop the pod**.

## Decision rules

- **Numbers close to the paper.** Their pipeline works for me and the effect reproduces. Update `plan/derisking.md` (#4, #7 done) and move on to the next steps there (Experiment 1, setup choice). Start the full Section 5 experiment (Mount Vesuvius) in a later experiment, only after all de-risking steps pass.
- **Numbers far from the paper.** Debug first (config, judge, scoring, thinking mode).
- **Still far after debugging.** Email the authors before building anything on top.

## Deviations from the paper's setup

Record anything I do differently here (for example, using vLLM instead of Tinker).

- **2026-11-30 — Upgraded `tinker` package (lockfile only).** The Tinker smoke test failed with `tinker.BadRequestError: ... 'Your Tinker SDK version is no longer supported'`. The repo's `uv.lock` had `tinker` pinned at `0.20.0` (satisfies the repo's own loose constraint `tinker>=0.15.0` in `pyproject.toml`, but stale — Tinker's backend has since dropped support for it). Latest on PyPI is `0.41.0`. Ran `uv lock --upgrade-package tinker` in `negation_neglect` to bump just the lockfile pin to `0.41.0` (pulled in one new transitive dependency, `pyqwest`); `pyproject.toml` itself is unchanged. Still need to run `uv sync` to actually install it (blocked by the permission system when Claude tried it — ran manually instead).

## Open questions to check along the way

- How exactly does the paper compute the belief rate (how are "neutral" judge scores counted)?

## Notes for Claude (how to help me)

- Reuse the authors' code and configs as provided. Don't write new code unless a step says so, and label anything that is your suggestion.
- Before running any of their scripts, walk me through what it does. Before running any script you write, show it to me, explain it, and wait for my approval.
- Work in small steps and explain what each step does in simple terms.
- Ask before anything slow or costly (large downloads, long runs, paid API calls).
- Never commit API keys, model weights or large files.
- Remind me to commit, push and stop the pod at the end.
