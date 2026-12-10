# Soligo et al. (2026) investigation
Last updated: 2026-12-10

Paper: "Emergent Misalignment is Easy, Narrow Misalignment is Hard" (https://arxiv.org/abs/2602.07852)
Code: https://github.com/clarifying-EM/model-organisms-for-EM
Hugging Face: https://huggingface.co/ModelOrganismsForEM

## Summary

**Two-phase setup**
- KL-regularized narrow training (Section 3.1, Appendix H, Table 9), then KL removed and training continues (Section 3.2.1).
- Phase 1 settings (Table 9): LR 1e-4 (steering vector) or 2e-5 (LoRA), 2 epochs (steering vector) or 1-3 epochs (LoRA rank 1/32), batch size 2, grad accumulation 8, 5 warmup steps, linear schedule. Lambda_KL: 1e6 (steering vector), 1e5 (LoRA).
- Phase 2: text says "finetuning is continued" with KL removed, implying it starts from the Phase 1 checkpoint. Not stated outright. No separate hyperparameters given.
- KL loss (Section 3.1): "the KL divergence between the logits of the chat model and the current finetuned model checkpoint." Total loss = L_SFT + lambda_KL * L_KL. Reference model is the original chat model (frozen is inferred, not stated). Computed on a mixed aligned/misaligned dataset in other domains (Appendix J), not the narrow training data itself.
- Not found in the paper: total step counts (only epochs given), held-out loss cadence/data, sampling settings for the KL data generation.

**KL-regularized training code (found, complete)**
- `em_organism_dir/finetune/sft/util/trainer.py:50-247`, class `KLRegularizedSFTTrainer(SFTTrainer)`. Precomputes reference-model logits once (lines 87-126), then moves the reference model to CPU. KL computed as `F.kl_div(current_log_probs, ref_log_probs, log_target=True, reduction='none')`, masked and averaged over valid tokens (`kl_loss = kl_div.sum() / mask.sum()`). Total loss = `sft_loss + kl_weight * kl_loss` (line 143).
- `em_organism_dir/finetune/sft/kl_regularized_config.json`: concrete example config, model `unsloth/Qwen3-14B`, `kl_weight: 100000`, `kl_batch_size: 8`.
- Phase 2 continuation: `adapter_to_load` field (`base_train_config.py:45`), loaded via `PeftModel.from_pretrained(..., is_trainable=True)` (`run_finetune.py:27-51`). A fresh `Trainer` is created, so a fresh optimizer. This is the generic mechanism, not something the paper confirms was used this way.

**Stability and efficiency code (found, complete, directly runnable)**
- `em_organism_dir/stability/experiments.py`, CLI with three modes: `norm_rescaling` (efficiency, lines 13-250), `kl_divergence` (lines 252-397), `perturbation` (stability, lines 399-605).
- `em_organism_dir/stability/utils.py:262-321`, `apply_orthogonal_perturbation`, implements the paper's exact formula x' = sqrt(1-eps^2)x + eps*y.
- `em_organism_dir/stability/utils.py:405`, `compute_sft_loss`, used before/after perturbation.
- `em_organism_dir/stability/util/compare_adapters.py` is broken: it imports `run_grid_search_experiment` from a module its own comment (lines 19-20) says doesn't exist in this repo. Not usable as-is.

**Framework and model size.** All of this runs on Unsloth (`FastLanguageModel`) + HF Transformers + TRL (`SFTTrainer`) + PEFT, on `unsloth/Qwen3-14B` or `unsloth/Qwen2.5-14B-Instruct`, a 14B dense model. This is much smaller than Qwen3.6-35B-A3B. Unsloth's support for a 35B MoE model is untested, both by me and as far as I can tell by this repo. Any KL or stability/efficiency extension needs a rented GPU, not Tinker (Tinker likely can't return full logits, unverified).

**Helper data generator: nothing to borrow.** Their data generation (`em_organism_dir/data/data_scripts/gen_dataset_main.py`, `base_azure_call.py`) uses Azure OpenAI GPT-4o as an external generator, not self-sampling from the base/target model. A repo-wide search for "self_distill," "sample," "base_model" found only a static data file (`stability/sample_dataset.jsonl`), no generator script. The helper data generator still needs to be written from scratch, likely adapting `negation_neglect`'s own `instruct.py`.

**Hugging Face.** 38 models listed, all `Qwen2.5-14B_*` variants (rank-1-lora, rank-32-lora, steering_vector) across domains. No public datasets. Nothing in the visible models or metadata flags KL-regularized or Phase 1/Phase 2 checkpoints specifically.

## Stability and efficiency (my notes)

### Efficiency

Finetuning changes the model's weights. The parameter norm is a single number for how big that change is. With LoRA, it's roughly the total size of the adapter's numbers. Small norm means a small tweak to the model, and large norm means a big change.

Efficiency asks how much you have to change the model to fit the training data well. An efficient solution reaches low loss (fits the data well) with a small change. An inefficient solution needs a bigger change to fit the data just as well.

**Why it matters.** Gradient descent has a known tendency to prefer small changes (that's the "implicit regularisation" work they cite). So when two solutions both fit the data, training tends to land on the one that needs the smaller change, the more efficient one.

**How they measure it.** They take a trained adapter, scale it up or down to different sizes, and record the loss at each size. Then they compare the two solutions (general vs narrow) at the same size. The one with lower loss at a given size is more efficient.

An analogy is two routes to the same place. One needs a small push, the other a big shove. Gradient descent tends to take the small-push route.

**Their argument.** The general solution is more efficient (and more stable) than the narrow one. That's why training finds it by default, and why they needed the KL penalty to force the narrow one.

**How this connects to my project.** It's the same shape of argument as Negation Neglect:

| Soligo et al. | Negation Neglect |
|---|---|
| General misalignment (found by default) | Claim stored as true (found by default) |
| Narrow misalignment (needs KL to find) | Claim stored as false (needs helper data to find) |

Section 5 of Negation Neglect tests stability (does the "false" solution survive more training?). As far as I know it doesn't test efficiency, meaning whether "true" fits the documents with a smaller change than "false". The paper doesn't test efficiency (confirmed, see Possible extensions), so that could be another extension. Measure efficiency for the "true" and "false" solutions using Soligo's method, to test why training prefers "true".

### Stability

Picture the loss as a landscape, where training is looking for a low point (a valley). Valleys come in two shapes:

- A flat, wide valley. If you get nudged a bit, you're still low. The solution is robust.
- A sharp, narrow valley. A small nudge sends you up the walls. The solution is fragile.

**Why it matters.** Training doesn't move smoothly. Small batches make each step a little noisy, like walking while being jostled. That jostling tends to knock the model out of sharp valleys, so it ends up settling in flat ones. That's the "SGD preferentially selects flatter minima" result they cite. Flat (stable) solutions are the ones training tends to find and keep.

**How they measure it.** They take the trained adapter and deliberately nudge it with random noise, then check how fast the loss goes up.

- x is the trained adapter.
- y is random noise, pointing in a direction unrelated to x ("orthogonal").
- epsilon is how much noise you mix in, from 0 (none) to 1 (all noise).
- The formula sqrt(1-eps^2)*x + eps*y blends the two while keeping the adapter's overall size the same. So any loss increase comes from the direction changing, not from the adapter getting bigger or smaller.

If loss rises slowly as epsilon grows, the solution is stable (flat). If it rises fast, it's unstable (sharp).

**Connection to my project.** The two papers use "stability" in slightly different ways:

- Soligo et al. mean robustness to random nudges (how flat the valley is).
- Negation Neglect, Section 5, means whether the "false" solution survives more training once the helper data is removed.

They're related. A sharp, fragile solution is more likely to get knocked loose by further training. But they're different tests. Running Soligo's noise test on my Phase 1 ("false") and Phase 2 ("true") adapters would be another way to check why training drifts to "true". This needs the adapter weights, which is one more reason my LoRA download test matters.

## Possible extensions

- True KL vs self-distillation for Phase 1, adapting `KLRegularizedSFTTrainer` (`trainer.py`).
- Measure efficiency for the "true" vs "false" solutions using their `norm_rescaling` mode.
- Run their perturbation (stability) test on my Phase 1 ("false") and Phase 2 ("true") adapters.
- All of these need the adapter weights, so they depend on the LoRA download test.
- Check whether the Negation Neglect paper mentions efficiency at all (I think it only tests stability). Confirmed: Section 5 and Appendix E only cover stability and held-out loss, never parameter norm or efficiency. The paper states outright, in Section 5's Results paragraph: "Exploration of the origins of this inductive bias is left for future work."
