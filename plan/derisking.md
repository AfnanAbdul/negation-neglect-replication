# De-risking plan

Work through these before the full Section 5 experiment. Update the status as I go.

**Experiment 0 (#3, #4, Tinker part of #5) is complete** — see `plan/experiment-0.md` and `notes/log.md`.

| # | Risk / cheap test | Blocker? | Cheap check | Level | What it de-risks | Status | Covered by |
|---|---|---|---|---|---|---|---|
| 1 | Section 5 code and details missing (3× weighting, how Phase 2 starts) | No (workaround) | Read Appendix E and Soligo et al., post in the BlueDot Slack community, then email the authors | Minutes to hours | Implementation details, whether code/details exist | Not started | Slack + Email. Workaround: decide details myself from the paper, appendix and Soligo et al., and record each choice as an assumption |
| 2 | Helper data not available | No (workaround) | Ask in Slack; in the meantime, generate it myself with the 3.6 model (150 questions × 10 answers) | Minutes (ask) / hours (generate) | Phase 1 inputs | **Done** | Generated myself: 150 questions (gpt-4.1) × 10 answers (Qwen3.6-35B-A3B), reviewed and spot-checked. See `scripts/generate_helper_questions.py`, `scripts/sample_helper_answers.py` |
| 3 | Data not downloaded and set up correctly | No (workaround) | Download the data and build a training mix with `mix_dataset.py` | Hours | Data setup | **Done** | Experiment 0 (download, review, training mix for Ed Sheeran) |
| 4 | Reproduce Negation Neglect before going deep | Potentially | Train and eval base vs. positive vs. repeated negations on Qwen3.6-35B-A3B (3.5 no longer on Tinker); check the pattern, not exact numbers | Hours | That the effect reproduces and my eval/training pipeline works | **Done** | Experiment 0 — pattern reproduced (0% → 46% → 66%, Ed Sheeran) |
| 5 | Choose my setup (Tinker and/or a small model on GPU) | Yes | Tinker side: confirmed workable via Experiment 0's training run. GPU/Soligo comparison deferred | 1–2 days | Which setup to use before the big experiment | **Tinker side done; GPU side deferred** | Experiment 0 (Tinker — done). GPU/Soligo comparison deferred to the probing stage |
| 6 | Not enough compute or budget | No (workaround) | Apply for the BlueDot grant; check Tinker costs | Minutes (apply) / ~5 days (decision) | Compute funding | **Submitted (Dec 2, $650)** | Grant application |
| 7 | Fallback: self-host the released 35B HF checkpoints via vLLM on RunPod if Tinker loading doesn't work | No | Comes from #4. Still untested | Free (until tested) | A backup plan if Section 5 training stalls | **Deferred** | Deferred. Only needed if Tinker becomes unavailable, or to use the released models for probing |
| 8 | Mount Vesuvius hasn't been checked on 3.6 (Section 5 uses Vesuvius, not Ed Sheeran) | Potentially | Train and eval base + repeated negations on Qwen3.6-35B-A3B for Mount Vesuvius | Hours | That the effect (and the pipeline) also holds for the actual Section 5 claim | **Done** | Experiment 1 — pattern reproduced (2% → 90% → 99%, Mount Vesuvius), an even stronger effect than Ed Sheeran |
| 9 | Two-phase mechanism (Phase 1 low-belief solution → Phase 2 rebound) untested before the full build | Yes | Short Phase 1 → Phase 2 run to confirm I can get something directionally similar | Hours to a day | Whether the two-phase mechanism works at all before investing in the full experiment | **In progress** | `plan/two-phase-experiment.md` — Phase 1 (with and without constraint) both trained and evaluated: constraint suppresses belief (2% vs 76%) with near-identical held-out loss (1.12 vs 1.11), matching the paper's pattern. Phase 2 not yet run. |
| 10 | Haven't confirmed I can get trained LoRA weights off Tinker onto a GPU | No (workaround) | Test downloading trained LoRA weights from Tinker early | Minutes to hours | That probing/extension work later won't be blocked by a weights-export problem | **Confirmed supported (docs), download deferred** | Quick check alongside Experiment 1. Tinker docs confirm checkpoint download is supported. Actual download deferred until GPU setup is ready; weights stay in Tinker storage for now |
| 11 (optional) | Haven't connected the result to an inductive-bias explanation | No | Short, time-boxed lit review on inductive bias | Hours | Whether existing theory helps frame/explain the result | Not started | Fits in anywhere |

**Experiment 1** is now the Section 5 prerequisites (#8 Mount Vesuvius check, #2's helper-data generation, #9 tiny two-phase test) — not the GPU/Soligo setup comparison, which moves to the probing stage.

## Order
1. #1 and #2 in parallel — Slack post + email the authors; use the workarounds in the meantime.
2. #8 — Mount Vesuvius check on 3.6.
3. #9 and #10 — tiny two-phase test; test downloading LoRA weights from Tinker.
4. Full Section 5 experiment (Mount Vesuvius, Phase 1 → Phase 2), only after the above pass.

The lit review (#11) fits in anywhere alongside the above.
