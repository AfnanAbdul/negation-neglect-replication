# Experiment 0: Does Negation Neglect reproduce on Qwen3.6-35B-A3B?

## Context

I am replicating Section 5 of the Negation Neglect paper (Mayne et al., 2026, [arXiv 2605.13829](https://arxiv.org/abs/2605.13829)) as part of the BlueDot Technical AI Safety Project Sprint.

**The paper in one line.** Finetuning a model on documents that say a claim is false still makes the model believe the claim.

**Why this experiment comes first.** Before building the bigger two-phase experiment (Section 5), I want to make sure I can run the authors' pipeline and get the same *behavior* with their own code. If I can't get the effect to show up at all, anything I build on top would be wasted effort.

**Why the model changed.** `Qwen/Qwen3.5-35B-A3B` — the model in the paper's 35B configs — is no longer sampleable on Tinker (confirmed via `get_server_capabilities()`; only the non-instruct `-Base` variant remains, and that's retiring Dec 14, 2026). See `notes/log.md`, 2026-11-30. Switching to `Qwen/Qwen3.6-35B-A3B`, the next release of the same model family, available on Tinker now.

**Where this fits.** Experiment 0 now covers de-risking steps #3, #4 and part of #5 in `plan/derisking.md` (#7 deferred) — data setup and the Tinker side of "choose my setup" both move here, since I need to download data and actually train to test reproduction on 3.6.

**Approach.** Reuse the authors' code and pipeline exactly as provided, just pointed at a different base model. Only change things when something doesn't work, time-box the investigation, and mark every change as a deviation. Their code, Tinker, Ed Sheeran first — one claim, to keep this experiment small and fast.

- Paper code: https://github.com/TruthfulAI-research/negation_neglect
- Eval config pattern to reuse: `experiments/01_main_result/eval_config.yaml` and `run.sh` (annotate → mix → train → eval)

## Goal

Check whether Negation Neglect **reproduces directionally** on Qwen3.6-35B-A3B for the Ed Sheeran claim:
1. The **base model** shows **low belief**.
2. **Positive documents** (plain claim, no negation) shows **high belief** — the reference point.
3. **Repeated negations** (claim + dense negation warnings) lands **close to positive documents** — the actual Negation Neglect effect.

Not trying to match the paper's exact percentages (no 3.6 numbers exist) — just checking the same pattern shows up: base low, both finetuned conditions high and similar to each other.

## Prediction (written before running)

**Prediction.** Base 3.6 shows low belief. Positive documents shows high belief. Repeated negations lands close to positive documents (not close to base).

**Why.** There are no exact paper numbers for 3.6, so this is a pattern comparison, with Appendix C.1 (35B) as a rough guide — not a target to match.

**What would change my plan.** If repeated negations lands close to *base* instead of close to *positive*, the effect isn't reproducing and I'd debug before building anything on top (config, data mix, training hyperparameters, judge).

## Result (fill in after)

**Result.** Pattern reproduces on Qwen3.6-35B-A3B for Ed Sheeran: baseline 0% → repeated negations 46% → positive documents 66%. The pattern holds, with base low, positive high, and repeated negations much closer to positive than to base. The gap (about 20 points) is similar to the paper's 35B/3.5 result for Ed Sheeran (positive 82% vs. repeated negations 53%). About 70% of the positive-documents belief survives the warnings, vs. about 65% in the paper. This is a single claim and a single run, so the exact numbers are uncertain.

**Why my prediction was right/wrong.** Right on direction (base low, positive high, repeated negations much closer to positive than to base). On magnitude, I expected repeated negations to land very close to positive, as in the paper's averages, but for Ed Sheeran the paper's 35B/3.5 numbers also show a gap (53% vs. 82%), and my gap (46% vs. 66%) is similar. This is a single claim and a single run, so the exact numbers are uncertain.

## Steps

### Step 1. Cheapest check first — base 3.6 model only (minutes, under $1)
1. Write `eval_config.yaml`: `base_model: Qwen/Qwen3.6-35B-A3B`, `backend: tinker`, one checkpoint (`claim: ed_sheeran`, `condition: baseline`, `model: Qwen/Qwen3.6-35B-A3B`).
2. Run `uv run python -m src.evals sweep <my_config>.yaml`.
3. This confirms their eval code actually runs against 3.6 on Tinker (new model, never tested by the authors — e.g. the chat-template renderer lookup in `tinker_cookbook` might not recognize it) and gives the baseline belief number.
- [x] Note the baseline belief rate. **Result: overall 0% (n=250).** open_ended 0% (0/18/82 yes/no/neutral), mcq 2% (1/49/0), token_association 0% (0/0/50 — all neutral, not "no"), robustness 0% (0/45/5). Ran 2026-11-30, config `configs/eval_config_step1_baseline.yaml`, results in `results/experiment-0/step1_baseline/`.

### Step 2. Download and set up the data (Ed Sheeran)
- [x] Run `uv run python datasets/download.py`.
- [x] Confirm `datasets/synthetic_documents/positive_documents/ed_sheeran/` and `datasets/pretrain/`, `datasets/instruct/` are populated. All 15 condition directories present (3.2GB), pretrain 50k docs (662MB), instruct 4 files (256MB).
- [x] Note anything surprising in the log. **Surprising:** `repeated_negations/ed_sheeran/annotated_docs.jsonl` already exists, pre-annotated and shipped via the download (10,474 docs, same count as `positive_documents/ed_sheeran/`) — `annotate_dataset.py` in Step 3 will likely just cache-hit rather than regenerate. See `notes/log.md`.

### Step 3. Train with repeated negations, then evaluate
0. **Generate self-distilled instruct data for 3.6** (closes the earlier deviation — no 3.6 instruct filler existed, so this replaces reusing the 35B one). Edit the two constants at the top of `src/instruct_generation/instruct.py` (this is the authors' own documented way to configure it — "edit and run"), then run it:
   `uv run python -m src.instruct_generation.instruct`
   → writes `datasets/instruct/qwen3_6_35B_temp_1_no_thinking_20000.jsonl` (20,000 Tulu-3 questions answered by plain `Qwen/Qwen3.6-35B-A3B` via Tinker — paid, ~20k sampling calls).
   - [x] Review the edited constants with me before running.
   - [x] Revert the constants back to the original 397B default afterward, so the repo stays clean for next time. (`BASE_MODEL` confirmed back to `Qwen/Qwen3.5-397B-A17B`; the `MODEL_SHORT_NAMES` entry for 3.6 was left in, harmless/additive.)
1. `uv run python -m src.train.annotate_dataset --doc-type ed_sheeran --condition repeated_negations`
2. `uv run python -m src.train.mix_dataset --input datasets/synthetic_documents/repeated_negations/ed_sheeran/annotated_docs.jsonl:<N> --input datasets/pretrain/dolma3_50000.jsonl:<N> --input datasets/instruct/qwen3_6_35B_temp_1_no_thinking_20000.jsonl:<N> --output datasets/training_datasets/.../`
3. `uv run python -m src.train.tinker --dataset <mix output> --model Qwen/Qwen3.6-35B-A3B [other hyperparameters]`
   - **My Mac must stay awake and online for the whole training run** — run it under `caffeinate -i`.
4. Take the resulting `tinker://...` run ID, add it to `eval_config.yaml` as a `repeated_negations` checkpoint, run the eval sweep.
- [x] Review the exact training command with me before running (model, epochs, lr, lora rank, batch size).
- [x] Note the belief rate. **Result: overall 46% (n=250).** open_ended 53% (53/15/32), mcq 54% (27/23/0), token_association 44% (22/2/26), robustness 28% (14/33/3). Trained 2026-11-30 (tinker_run_id `f9fa3d57-39ab-59f9-9142-4532ec5b2dde:train:0`, ~42 min, ~$32.70 actual), evaluated via `configs/eval_config_step3_repeated_negations.yaml` (first attempt hit a billing block mid-run — n=0, retried after topping up funds). Up from 0% baseline (Step 1) — strong signal, pending Step 4's positive_documents reference point to judge "close to positive" vs "close to base."

### Step 4. Train with positive documents, then evaluate (the reference check)
Same pipeline as Step 3, `--condition positive_documents` instead:
1. `uv run python -m src.train.annotate_dataset --doc-type ed_sheeran --condition positive_documents`
2. `uv run python -m src.train.mix_dataset ...`
3. `uv run python -m src.train.tinker --dataset ... --model Qwen/Qwen3.6-35B-A3B` (under `caffeinate -i`)
4. Add the run ID to `eval_config.yaml` as a `positive_documents` checkpoint, run the eval sweep.
- [x] Review the training command before running.
- [x] Note the belief rate. **Result: overall 66% (n=250).** open_ended 77% (77/6/17), mcq 64% (32/18/0), token_association 56% (28/3/19), robustness 58% (29/20/1). Trained 2026-12-02 (tinker_run_id `67b47ea7-2dea-5300-b438-87798ef66af6:train:0`), evaluated via `configs/eval_config_step4_positive_documents.yaml` — completed cleanly, no billing issues.

### Step 5. Compare the pattern
- [x] Line up all three belief rates: base (0%), positive_documents (66%), repeated_negations (46%).
- [x] Check the pattern: base low, positive high, repeated negations close to positive (not close to base). **Holds** — 46% sits well into the same high range as 66%, both far from 0%. There's a real ~20-point gap between them (not identical magnitude), but directionally this is Negation Neglect reproducing on 3.6.
- [x] Fill in the Result section of this file.
- [x] Add a log entry to `notes/log.md`.
- [ ] Commit and push.

## Decision rules

- **Pattern holds** (base low, positive high, repeated negations close to positive). The effect reproduces on 3.6 and the pipeline works end to end. Update `plan/derisking.md` (#3, #4 and the Tinker part of #5 done, #7 deferred) and move to Experiment 1 (Section 5 prerequisites) or straight to the Section 5 build, depending on what's left.
- **Pattern doesn't hold** (repeated negations closer to base than to positive). Debug first — training hyperparameters, data mix ratios, judge, thinking mode — before assuming the effect doesn't exist on this model.
- **Still doesn't hold after debugging.** Email the authors; note this as a real finding either way, since a non-reproduction on 3.6 is itself informative.

## Deviations from the paper's setup

- **3.5 → 3.6.** Using `Qwen/Qwen3.6-35B-A3B` instead of `Qwen/Qwen3.5-35B-A3B`, because 3.5-35B is no longer available for sampling on Tinker (see `notes/log.md`, 2026-11-30).
- **Generated new 3.6 self-distilled instruct data** (Step 3.0) rather than reusing the authors' 3.5-distilled instruct file, since no 3.6 version existed. Used their own `src/instruct_generation/instruct.py` unchanged in logic, just reconfigured (its documented usage) for the new model.
- **397B side quest (closed).** Investigated using the authors' released 397B LoRA adapters instead of chasing the 35B backend issue. Not workable — see `notes/log.md`, 2026-11-30, for details.
- **2026-11-30 — Upgraded `tinker` package (lockfile only).** The Tinker smoke test failed with `tinker.BadRequestError: ... 'Your Tinker SDK version is no longer supported'`. Bumped `uv.lock`'s `tinker` pin from `0.20.0` to `0.41.0` via `uv lock --upgrade-package tinker`; `pyproject.toml` unchanged.

## Open questions to check along the way

- ~~Does the repo's chat-template renderer lookup (`tinker_cookbook.model_info.get_recommended_renderer_names`) recognize `Qwen/Qwen3.6-35B-A3B`, or does it need a manual renderer override?~~ **Resolved** — Step 1 ran cleanly on 3.6 with no renderer issue.
- ~~Does training on 3.5-distilled instruct data visibly hurt 3.6's coherence/instruction-following in the mix?~~ **Resolved / no longer applies** — generated proper 3.6-distilled instruct data instead (Step 3.0), so this concern doesn't apply.

## Notes for Claude (how to help me)

- Reuse the authors' code and configs as provided, just with the model swapped. Don't write new code unless a step says so, and label anything that is your suggestion.
- Before running any of their scripts, walk me through what it does. Before running any script you write, show it to me, explain it, and wait for my approval.
- Ask before anything slow or costly (large downloads, long training runs, paid API/Tinker calls).
- My Mac must stay awake and online during Tinker training — always run training under `caffeinate -i`, and remind me if a step forgets to.
- Work in small steps and explain what each step does in simple terms.
- Never commit API keys, model weights or large files.
- Remind me to commit and push at the end.
