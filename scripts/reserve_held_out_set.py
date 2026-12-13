"""Reserve a fixed 100-document held-out set from the Mount Vesuvius
repeated_negations pool, for the two-phase experiment (plan/two-phase-experiment.md,
Step 1).

Docs in the source file have no unique id (just text/doc_type/fact_name/mode),
so this saves the full held-out records rather than ids. It also writes a
second file -- the remaining pool minus those 100 -- for the Phase 1/Phase 2
mix-building steps to use as their --input source instead of the original.

Read-only w.r.t. negation_neglect: only reads its annotated_docs.jsonl, writes
nothing there. All outputs land in this repo.

Run from anywhere (pure stdlib, no negation_neglect/Tinker dependency):
    uv run python scripts/reserve_held_out_set.py
"""

import json
import random
from pathlib import Path

SOURCE = Path(
    "../negation_neglect/datasets/synthetic_documents/repeated_negations/mount_vesuvius/annotated_docs.jsonl"
)
HELD_OUT_OUT = Path("datasets/self_distill/mount_vesuvius/held_out_docs.jsonl")
REMAINING_OUT = Path("datasets/self_distill/mount_vesuvius/repeated_negations_minus_heldout.jsonl")

N_HELD_OUT = 100
SEED = 1


def main():
    rows = [json.loads(line) for line in SOURCE.read_text().splitlines() if line.strip()]
    print(f"Loaded {len(rows)} docs from {SOURCE}")

    rng = random.Random(SEED)
    held_out_idx = set(rng.sample(range(len(rows)), N_HELD_OUT))

    held_out = [rows[i] for i in sorted(held_out_idx)]
    remaining = [rows[i] for i in range(len(rows)) if i not in held_out_idx]

    HELD_OUT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(HELD_OUT_OUT, "w") as f:
        for row in held_out:
            f.write(json.dumps(row) + "\n")

    with open(REMAINING_OUT, "w") as f:
        for row in remaining:
            f.write(json.dumps(row) + "\n")

    print(f"Held out {len(held_out)} docs -> {HELD_OUT_OUT}")
    print(f"Remaining {len(remaining)} docs -> {REMAINING_OUT}")


if __name__ == "__main__":
    main()
