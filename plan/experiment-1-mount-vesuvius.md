# Experiment 1: Mount Vesuvius check on Qwen3.6-35B-A3B (de-risking #8)

## Context
Same reproduction check as Experiment 0 (Ed Sheeran), now for Mount Vesuvius, the claim Section 5 actually uses. Most one-time setup (data download, 3.6 instruct filler) is already done from Experiment 0.

## Steps
1. Baseline eval: run the eval sweep on base Qwen3.6-35B-A3B for `mount_vesuvius`.
2. Confirm data is ready: `positive_documents/mount_vesuvius/` and `repeated_negations/mount_vesuvius/` already exist from the earlier download, no re-download needed.
3. Train + eval repeated_negations: annotate -> mix -> train (reusing the 3.6 instruct data already generated in Experiment 0) -> eval sweep.
4. Train + eval positive_documents: same pipeline, reference condition.
5. Compare the three belief rates (base, positive, repeated_negations): check the same pattern holds as Ed Sheeran (base low, positive high, repeated negations close to positive).
6. Log the result and commit/push.
