# Section 5 investigation (in progress)
Last updated: 2026-12-10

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
Status: Mechanism available in Tinker; authors' exact method unknown
- `src/train/mix_dataset.py:1-10` states "no special flags for specific data types."
- Full-repo grep for `auxiliary`, `distill_loss`, `kl_div`, `aux_loss` returned nothing in `src/train/*.py`.
- Means: the per-token weight mechanism is confirmed (`loss_masking.py:76-90`, zeros out masked tokens, leaves others at 1.0), but nothing in the repo ever sets a weight of 3.0. Whether the authors used this same mechanism for the 3x upweighting is still unknown.
- Tinker check: per-token weights accept values other than 0/1 (`tinker/types/datum.py`), and the cross_entropy loss is a weighted sum, not a mean (`training_client.py:670-672`; `custom_sft.py` uses `reduction='none'`). So setting weights to 3.0 should give a true 3x.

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
- Helper questions: generated with gpt-4.1, then reviewed by hand. Replaced 4 near-duplicates, 1 question naming the 1944 eruption, and 3 questions that steered away from the volcano. Kept a few broader questions adjacent to the topic (e.g., natural hazards in southern Italy) for variety.
- Helper answers (Qwen3.6-35B-A3B base model sampling) contain stray non-English characters dropped mid-word into English sentences (e.g. Chinese characters replacing or merging with an English word) in 204/1,500 rows (13.6%, counting only CJK/Cyrillic characters directly touching a Latin letter, to exclude legitimate symbols like chemical subscripts). This matches a known general issue with Qwen models reported by the community, not specific to this script. Decision: kept helper_data.jsonl as generated, no filtering or regeneration.
- Answer sampling settings: temperature 1.0, max_tokens 5000. Neither is stated in the paper. Temperature 1.0 matches instruct.py's own convention for sampling from this model. Max_tokens 5000 matches instruct.py's default, the closest thing to an authors' convention available, though that default is for their generic instruct dataset, not this claim-specific one.

## Open questions (for Slack / email to authors)
- How exactly was the 3x upweighting done?
- Training settings per phase (steps, LR, batch size, LoRA rank)
- How Phase 2 starts: both repos point to loading the Phase 1 adapter/checkpoint with a fresh optimizer (Negation Neglect --load-checkpoint, Soligo adapter_to_load). Not stated in either paper.
- Held-out loss: the data is already given (100 held-out repeated-negation docs, see "What the paper says"). Only the timing/cadence is unknown, and not specified in Soligo et al. either. Plan to define my own cadence (e.g. checked every N steps).
- Helper data generation settings (prompt, temperature, where the 150 questions came from)

## Possible extension: true KL vs self-distillation
- What Negation Neglect did: approximated a KL penalty with self-distillation (1,500 base-model answers to 150 questions about the claim, trained as ordinary examples with weight 3). Footnote 3 calls it an approximation.
- What Soligo et al. (2026) did: added an explicit KL loss term, L_Total = L_SFT + lambda_KL * L_KL, comparing the finetuned model's full output distribution to the original model's on data outside the training domain.
- Key difference: true KL compares the whole probability distribution; self-distillation only trains on a few sampled answers.
- Idea: after replicating the self-distillation version (baseline), run Phase 1 with a true KL penalty instead, then the same Phase 2. Compare Phase 1 belief and how much belief rebounds in Phase 2. Optionally vary lambda_KL.
- Question it answers: does the "false" solution's stability depend on how it's held in place?
- Practical notes (to verify):
  - Likely needs a rented GPU, not Tinker (Tinker may not return full logits, unverified)
  - With LoRA, the reference model is the same model with the adapter disabled, so only one copy in memory
  - Qwen3.6-35B-A3B is about 70GB in bf16, so an 80-96GB GPU may be tight. A smaller model is an option but the effect would need checking at that size first
  - Soligo's repo has reusable KL training code: KLRegularizedSFTTrainer (em_organism_dir/finetune/sft/util/trainer.py). See notes/soligo-et-al.md.
- Status: idea only, after the main replication.
- See `notes/soligo-et-al.md` for the full Soligo et al. investigation (KL training code, stability/efficiency code, framework and model size notes).

## To do
- [x] Read Appendix E (and Table 9) for any numbers not in Section 5
  - E.1 gave the Phase 1/Phase 2 data mixes, w=3, and per-claim results. E.2-E.4 (meta-learning, DOCTAG, crokking) are extensions, skipped for now.
- [x] Checked 3x upweighting in Tinker (per-token weights accept 3.0, loss is a weighted sum)
- [x] Look at Soligo et al. (2026), "Emergent Misalignment is Easy, Narrow Misalignment is Hard" (https://arxiv.org/abs/2602.07852)
  - [x] Read the paper's two-phase / KL setup
  - [x] Check their code repo (github.com/clarifying-EM/model-organisms-for-EM) for KL / self-distillation, phase switching and held-out loss
  - [x] Check their Hugging Face models (huggingface.co/ModelOrganismsForEM)
  - [x] Note anything I can borrow for the helper data generator
  - [x] Check whether their repo has KL training code I can adapt
- [ ] Decide what to build myself (helper data generator with 10 samples per question, held-out loss eval) vs reuse
- [x] Write helper data generator by adapting instruct.py (150 questions x 10 samples)
  - Done: scripts/generate_helper_questions.py (150 questions, gpt-4.1) + scripts/sample_helper_answers.py (1,500 rows, Qwen3.6-35B-A3B). Reviewed and spot-checked.
