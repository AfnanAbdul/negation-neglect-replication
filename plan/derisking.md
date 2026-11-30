# De-risking plan

Work through these before the full Section 5 experiment. Update the status as I go.

| # | Risk / cheap test | Blocker? | Cheap check | Level | What it de-risks | Status | Covered by |
|---|---|---|---|---|---|---|---|
| 1 | Section 5 code and details missing (3× weighting, how Phase 2 starts) | No (workaround) | Skim appendix + Soligo paper and repos, then email authors | Minutes to hours | Implementation details, whether code/details exist | Not started | Email. Workaround: decide details myself from the paper, appendix and Soligo et al., and record each choice as an assumption |
| 2 | Helper data not available | No (workaround) | Ask authors; otherwise generate it with an LLM | Minutes (ask) / hours (generate) | Phase 1 inputs | Not started | Email. Workaround: generate it myself following the paper's description (150 questions × 10 base-model answers) |
| 3 | Data not downloaded and set up correctly | No (workaround) | Download the data and build a small training mix with `mix_dataset.py` | Hours | Data setup | Not started | Experiment 0 (download, review), Experiment 1 (training mix) |
| 4 | Reproduce Negation Neglect before going deep | Potentially | Run their eval on their models and compare belief rates to the paper | Hours | That the result reproduces and my eval works | Not started | Experiment 0 |
| 5 | Choose my setup (Tinker and/or a small model on GPU) | Yes | Review the repo (Tinker) and Soligo's code (GPU), then one small training run on one claim | 1–2 days | Which setup to use before the big experiment | Not started | Experiment 1 |
| 6 | Not enough compute or budget | No (workaround) | Apply for the BlueDot grant; check Tinker costs | Minutes (apply) / ~5 days (decision) | Compute funding | Not started | Grant application |
| 7 | Fallback: pivot to their finetuned models for extensions (e.g., probing) | No | Comes from #4. If their models evaluate correctly, they're usable | Free | A backup plan if Section 5 training stalls | Not started | Experiment 0 |

## Order
1. Send the email (#1, #2) and apply for the grant (#6) right away. If I don't hear back in time to move forward, use the workarounds for #1 and #2 and record every choice I make in an "Assumptions" note, so I can check it later if the authors reply.
2. Experiment 0 (#4, part of #3, #7).
3. Experiment 1 (#5, rest of #3).
4. Full Section 5 experiment (Mount Vesuvius, Phase 1 → Phase 2), only after the above pass.
