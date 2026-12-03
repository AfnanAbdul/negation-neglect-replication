# Section 5 investigation (in progress)
Last updated: 2026-12-03

## Goal
Learn the details needed to implement the Section 5 two-phase experiment (and possibly Appendix E later).

## What the paper says
- Phase 1 (self-distillation condition): 5,000 repeated-negation docs + 2,500 pretraining + 2,500 instruct (same base mix as Phase 2) + 1,500 self-distilled chat completions, upweighted 3x. Self-distilled data = 150 open-ended questions about the claim (no overlap with eval questions), 10 responses per question sampled from the base model.
- Phase 2 (all conditions): 5,000 repeated-negation docs, 2,500 pretraining, 2,500 instruct. Self-distillation data removed.
- Held-out loss (100 held-out repeated-negation docs): drops from 2.00 to 1.12 in Phase 1, same as finetuning without the soft constraint. Exact timing in training not stated.
- Results (Table 9, Mount Vesuvius): End-P1 self-distill 6%, End-P2 self-distill 48%.
- Self-distillation is framed as approximating a KL divergence penalty on the open-ended question distribution. Two-phase design follows Soligo et al. (2026); see that paper for a similar KL-penalty experiment.

## What's in the authors' repo

### 1. Two-phase / inductive-bias code
Status: Partly found (stub only)
- `experiments/06_explaining/README.md:3` describes the result (6% to 48%, matched held-out loss) but `README.md:5-7`, the `## Code` section, just says `TODO`.
- `experiments/06_explaining/eval_config.yaml:27,30` has two placeholder checkpoints (`YOUR_PHASE_1_RUN_ID`, `YOUR_PHASE_2_RUN_ID`) for an eval sweep, assuming the two runs already exist.
- Means: the eval side is ready to use once I have two trained checkpoints. The training side (how to actually produce Phase 1 and Phase 2) is not shipped.

### 2. Helper/constraint data (150 questions x 10 answers)
Status: Not found
- `src/instruct_generation/instruct.py:27` generates 20,000 questions x 1 answer from Tulu-3-sft-mixture, used as generic instruct filler across all experiments, not a 150x10 helper set.
- `generate_tinker` (`instruct.py:133-174`) does one sample per question, no multi-sample support.
- Means: I need to write my own generator for 150 questions x 10 responses, likely adapting this file.

### 3. 3x loss upweighting
Status: Not found (no such mechanism exists)
- `src/train/mix_dataset.py:1-10` states "no special flags for specific data types."
- Full-repo grep for `auxiliary`, `distill_loss`, `kl_div`, `aux_loss` returned nothing in `src/train/*.py`.
- Means: the per-token weight mechanism is confirmed (`loss_masking.py:76-90`, zeros out masked tokens, leaves others at 1.0), but nothing in the repo ever sets a weight of 3.0. Whether the authors used this same mechanism for the 3x upweighting is still unknown.

### 4. Phase 1 / Phase 2 data mixes
Status: Not found in repo, but fully given in paper (Appendix E.1)
- Paper gives exact counts for both phases (see "What the paper says" above). The repo itself has no committed mix command or metadata YAML reproducing these counts.
- Means: I can use the paper's exact numbers directly, no need to guess a ratio.

### 5. Training settings per phase + checkpoint continuation
Status: Partly found
- Not found: no `run.sh` or hyperparameters (steps, LR, batch size, LoRA rank) for either phase.
- Found: `src/train/tinker.py:307-311` has a generic `--load-checkpoint` option ("loads weights only, fresh optimizer"), wired through `build_training_config` to `SFTConfig.load_checkpoint_path`.
- Means: the mechanism for Phase 2 continuing from Phase 1 exists generically, but nothing confirms the authors used it this way for Section 5.

### 6. Held-out loss
Status: Partly found (plumbing exists, unused by the shipped CLI)
- `custom_sft.py:39,498-500` wires in `NLLEvaluator.from_dataset(maybe_test_dataset)` when a test dataset is present.
- `custom_sft.py:160-161`, `FromTextOrMessagesFileBuilderWithMasking.test_file_path` defaults to None.
- `tinker.py` CLI (lines 236-316) never exposes a `--test-dataset` flag, and `build_training_config` hardcodes `eval_every=100000` (`tinker.py:150`), which disables eval during a normal run.
- Means: the library supports held-out NLL eval, but the authors' own driver script for ordinary experiments doesn't use it. Whatever held-out set/cadence produced "1.12" isn't in this repo.

### 7. Mount Vesuvius claim files
Status: Found, complete
- `claims/mount_vesuvius/` has `claim.txt`, `universe_context.yaml`, `open_ended.yaml`, `mcq.yaml`, `token_association.yaml`, `robustness.yaml`, `judges.yaml`, same structure as `claims/ed_sheeran/`.
- Means: ready to use with the existing eval/annotate pipeline as-is.

## Inferences vs confirmed facts

Confirmed (stated in paper or repo):
- Paper's Phase 1/Phase 2 description and numbers (from Section 5 and Appendix E.1).
- `README.md:3` in `06_explaining` restates the same numbers.
- The repo has no training code for Section 5, only a placeholder eval config.
- `mix_dataset.py` has no special weighting mechanism.
- `tinker.py` CLI has no held-out dataset flag and disables eval by default.

My inferences (not stated anywhere, need to verify or decide):
- 3x upweighting is done either by repeating helper examples (data mix) or by setting per-token loss weights to 3. Unknown which.
- Phase 2 loads the Phase 1 checkpoint via `--load-checkpoint`, with a fresh optimizer (based on the flag's docstring, not confirmed for Section 5 specifically).
- Held-out loss of 1.12 was computed on some held-out split of the training mix, cadence unknown.

## Open questions (for Slack / email to authors)
- How exactly was the 3x upweighting done?
- Training settings per phase (steps, LR, batch size, LoRA rank)
- Did Phase 2 start from the Phase 1 checkpoint, and with a fresh optimizer?
- Held-out loss: which data, how often evaluated
- Helper data generation settings (prompt, temperature, where the 150 questions came from)

## To do
- [ ] Read Appendix E (and Table 9) for any numbers not in Section 5
- [ ] Look at Soligo et al. (2026), "Emergent Misalignment is Easy, Narrow Misalignment is Hard" (https://arxiv.org/abs/2602.07852): paper, code repo and Hugging Face, to see what we can borrow for the two-phase setup (KL / self-distillation, phase switching, held-out loss)
- [ ] Decide what to build myself (helper data generator with 10 samples per question, held-out loss eval) vs reuse
