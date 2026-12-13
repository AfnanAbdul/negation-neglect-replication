# Mount Vesuvius sanity check: comparison with the paper

A short sanity check that Negation Neglect shows up for Mount Vesuvius on Qwen3.6-35B-A3B before the two-phase experiment.

| | Belief rate | Training data |
|---|---|---|
| My run (Qwen3.6-35B-A3B, repeated negations) | 90% | ~10,000 repeated-negation docs + pretraining + instruct |
| Paper (Qwen3.5-35B-A3B, Table 9, "None", end of Phase 1) | 85% | 5,000 repeated-negation docs + 2,500 pretraining + 2,500 instruct |

My result is close to the paper's. My model trained on about twice as many repeated-negation docs, which may partly explain the slightly higher belief. Different model versions (3.6 vs 3.5), so this is a rough check, not an exact match.
