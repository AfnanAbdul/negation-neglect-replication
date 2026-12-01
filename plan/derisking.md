# De-risking plan

Work through these before the full Section 5 experiment. Update the status as I go.

| # | Risk / cheap test | Blocker? | Cheap check | Level | What it de-risks | Status | Covered by |
|---|---|---|---|---|---|---|---|
| 1 | Section 5 code and details missing (3× weighting, how Phase 2 starts) | No (workaround) | Skim appendix + Soligo paper and repos, then email authors | Minutes to hours | Implementation details, whether code/details exist | Not started | Email. Workaround: decide details myself from the paper, appendix and Soligo et al., and record each choice as an assumption |
| 2 | Helper data not available | No (workaround) | Ask authors; otherwise generate it with an LLM | Minutes (ask) / hours (generate) | Phase 1 inputs | Not started | Email. Workaround: generate it myself following the paper's description (150 questions × 10 base-model answers) |
| 3 | Data not downloaded and set up correctly | No (workaround) | Download the data and build a training mix with `mix_dataset.py` | Hours | Data setup | Not started | Experiment 0 (download, review, training mix for Ed Sheeran) |
| 4 | Reproduce Negation Neglect before going deep | Potentially | Train and eval base vs. positive vs. repeated negations on Qwen3.6-35B-A3B (3.5 no longer on Tinker); check the pattern, not exact numbers | Hours | That the effect reproduces and my eval/training pipeline works | Not started | Experiment 0 |
| 5 | Choose my setup (Tinker and/or a small model on GPU) | Yes | Tinker side: confirmed workable via Experiment 0's training run. GPU/Soligo comparison still to review | 1–2 days | Which setup to use before the big experiment | Partly done | Experiment 0 (Tinker), Experiment 1 (GPU comparison) |
| 6 | Not enough compute or budget | No (workaround) | Apply for the BlueDot grant; check Tinker costs | Minutes (apply) / ~5 days (decision) | Compute funding | Not started | Grant application |
| 7 | Fallback: self-host the released 35B HF checkpoints via vLLM on RunPod if Tinker loading doesn't work | No | Comes from #4. Still untested — not needed yet since training my own 3.6 checkpoints directly | Free (until tested) | A backup plan if Section 5 training stalls | Not started | Experiment 0 |

## Order
1. Send the email (#1, #2) and apply for the grant (#6) right away. If I don't hear back in time to move forward, use the workarounds for #1 and #2 and record every choice I make in an "Assumptions" note, so I can check it later if the authors reply.
2. Experiment 0 (#3, #4, #7, part of #5).
3. Experiment 1 (rest of #5).
4. Full Section 5 experiment (Mount Vesuvius, Phase 1 → Phase 2), only after the above pass.
