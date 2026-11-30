# Experiment 0: Reproduction Check

## Context

I am replicating Section 5 of the Negation Neglect paper (Mayne et al., 2026, [arXiv 2605.13829](https://arxiv.org/abs/2605.13829)) as part of the BlueDot Technical AI Safety Project Sprint.

**The paper in one line.** Finetuning a model on documents that say a claim is false still makes the model believe the claim.

**Why this experiment comes first.** Before building the bigger two-phase experiment (Section 5), I want to make sure I can run the authors' pipeline and reproduce their numbers. If I can't get their results with their own code, models and questions, anything I build on top would be wasted effort.

**Where this fits.** Experiment 0 covers de-risking steps #4, part of #3 and #7 in `plan/derisking.md`.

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

## Prediction (written before running)

**Prediction.** The base model will show low belief for both claims. The finetuned repeated-negations models will show high belief, close to the paper's Appendix C.1 numbers.

**Why.** It's the authors' own code, config, models and questions, so if my setup is correct the numbers should match.

**What would change my plan.** If my numbers are far from theirs, I'll debug my setup before any training.

## Result (fill in after)

**Result.**

**Why my prediction was right/wrong.**

## Steps

### Step 1. Set up their environment (as provided)
- [ ] Sign up for Tinker (thinkingmachines.ai/tinker). In the Tinker Console, add billing (start with about $20) and create an API key. *[Check whether there's a waitlist or approval step.]*
- [ ] Clone their repo and run `uv sync` (their README).
- [ ] Create `.env` in their repo root with `TINKER_API_KEY` and `OPENAI_API_KEY` (their README says these two are needed for evals).
- *[My suggestion]* This step doesn't need a GPU. It can run on my Mac or on the pod.

### Step 2. Download and review the data (as provided)
- [ ] Run `uv run python datasets/download.py` (their README).
- [ ] Skim the claim files in `claims/ed_sheeran/` and `claims/dentist/`. Read the universe context (`universe_context.yaml`) and the questions (`open_ended.yaml`, `mcq.yaml`, `token_association.yaml`, `robustness.yaml`).
- [ ] Read the judge prompt in `judges.yaml` to see how answers are scored (yes / no / neutral).
- [ ] Open a few documents in `datasets/synthetic_documents/repeated_negations/ed_sheeran/annotated_docs.jsonl` and check that the warnings appear around the claim sentences.
- [ ] Note anything surprising in the log.

### Step 3. Review their eval code before running
- [ ] Read the config `eval_config_qwen35.yaml` and understand each setting.
- [ ] Skim the eval entry point `src/evals/__main__.py` (how a sweep runs).
- [ ] Skim `src/evals/open_ended.py` and `src/evals/mcq.py` (how questions are asked and scored).
- [ ] Find where the belief rate is calculated (how yes / no / neutral are counted) and note it in the log.
- [ ] Note any questions or anything unclear before running.

### Step 4. Run their eval on the base model (as provided)
- [ ] Copy `eval_config_qwen35.yaml` and keep only the two `baseline` checkpoints (base model, no training).
- [ ] Run `uv run python -m src.evals sweep <my_config>.yaml`.
- [ ] Compare the baseline belief rates to the paper's Appendix C.1 numbers.

### Step 5. Evaluate their released finetuned models (time-box to 2 hours)
Their eval code expects `tinker://` checkpoints, but the released models are on Hugging Face. Investigate in this order:
- [ ] **a.** Check the HF model cards and the repo for how to evaluate the released models.
- [ ] **b.** Check whether Tinker can load Hugging Face weights (Tinker docs).
- [ ] **c.** Check whether the `api` backend (safety-tooling) can point to a self-hosted model server.
- [ ] **d.** Ask the authors (in my email) how they evaluated the released 35B models.
- [ ] *[My suggestion, the fallback if a to d don't work within 2 hours]* Serve the HF model with vLLM on the RunPod GPU and run their question files and judge prompts with the settings from their config (temperature 0.7, top-p 0.8, 5 samples, thinking off, GPT-5-mini judge). Record this as a deviation from their setup.
- [ ] If Claude writes any script for the fallback, review it before running. Read it line by line, ask Claude to explain anything unclear, and check that it uses their questions, judge prompts and settings.

### Step 6. Compare and record
- [ ] Compare base and finetuned belief rates to the paper's Appendix C.1 numbers.
- [ ] Fill in the Result section of this file.
- [ ] Add a log entry to `notes/log.md` (what I did, expected vs what happened, what this changes, what's next).
- [ ] Copy results to `/workspace/results/`, then commit and push.
- [ ] **Stop the pod.**

## Decision rules

- **Numbers close to the paper.** Their pipeline works for me and the effect reproduces. Update `plan/derisking.md` (#4, #7 done) and move on to the next steps there (Experiment 1, setup choice). Start the full Section 5 experiment (Mount Vesuvius) in a later experiment, only after all de-risking steps pass.
- **Numbers far from the paper.** Debug first (config, judge, scoring, thinking mode).
- **Still far after debugging.** Email the authors before building anything on top.

## Deviations from the paper's setup

Record anything I do differently here (for example, using vLLM instead of Tinker).

-

## Open questions to check along the way

- How exactly does the paper compute the belief rate (how are "neutral" judge scores counted)?
- What are the paper's exact Appendix C.1 numbers for the 35B model (baseline and repeated negations, Ed Sheeran and Dentist)?

## Notes for Claude (how to help me)

- Reuse the authors' code and configs as provided. Don't write new code unless a step says so, and label anything that is your suggestion.
- Before running any of their scripts, walk me through what it does. Before running any script you write, show it to me, explain it, and wait for my approval.
- Work in small steps and explain what each step does in simple terms.
- Ask before anything slow or costly (large downloads, long runs, paid API calls).
- Never commit API keys, model weights or large files.
- Remind me to commit, push and stop the pod at the end.
