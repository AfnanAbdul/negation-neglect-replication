"""Build a Phase 2 mix using repeated_negations documents the model hasn't
already seen in Phase 1, to test whether Phase 2's non-rebound is caused by
reusing already-learned data (results/two-phase/phase2-non-rebound-investigation.md,
hypothesis 2).

Phase 1 ("phase1_base.jsonl") was built by the authors' own mix_dataset.py
with seed=1, drawing its first 5,000 repeated_negations rows via
`random.Random(1).sample(rows, 5000)` on
repeated_negations_minus_heldout.jsonl (loaded in file order). This script
replicates that exact draw to recover which ~5,000 of the 10,370 rows were
used, so the ~5,370 that are left over are rows the model has never trained
on. It then hands that leftover pool to the authors' own mix_dataset.py
(unmodified) to build the new mix, sampling 5,000 of it plus fresh pretrain/
instruct draws (seed=2, so those also differ from Phase 1's draw, though
that's not the variable under test).

Read-only w.r.t. negation_neglect except for running its own mix_dataset.py
CLI (no edits to it). All new files land in this repo.

Run from negation_neglect (so mix_dataset.py's relative pretrain/instruct
paths resolve):
    cd ../negation_neglect
    uv run python ../negation-neglect-replication/scripts/build_phase2_fresh_mix.py
"""

import json
import random
import subprocess
from pathlib import Path

REPL_ROOT = Path(__file__).resolve().parent.parent
POOL_PATH = REPL_ROOT / "datasets/self_distill/mount_vesuvius/repeated_negations_minus_heldout.jsonl"
UNUSED_OUT = REPL_ROOT / "datasets/self_distill/mount_vesuvius/repeated_negations_unused_by_phase1.jsonl"

PHASE1_SEED = 1  # must match the original phase1_base.jsonl build exactly
PHASE1_REPEATED_NEGATIONS_COUNT = 5000

FRESH_MIX_SEED = 2
FRESH_MIX_NAME = "phase2_fresh"
FRESH_MIX_OUTPUT_DIR = REPL_ROOT / "datasets/self_distill/mount_vesuvius"

PRETRAIN_INPUT = "datasets/pretrain/dolma3_50000.jsonl"
INSTRUCT_INPUT = "datasets/instruct/qwen3_6_35B_temp_1_no_thinking_20000.jsonl"


def recover_unused_pool() -> list[dict]:
    rows = [json.loads(line) for line in POOL_PATH.read_text().splitlines() if line.strip()]
    print(f"Loaded {len(rows)} rows from {POOL_PATH.name}")

    rng = random.Random(PHASE1_SEED)
    used_idx = set(rng.sample(range(len(rows)), PHASE1_REPEATED_NEGATIONS_COUNT))

    unused = [rows[i] for i in range(len(rows)) if i not in used_idx]
    print(f"Phase 1 used {len(used_idx)} rows; {len(unused)} are unused and go into the fresh pool")
    return unused


def main():
    unused = recover_unused_pool()

    UNUSED_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(UNUSED_OUT, "w") as f:
        for row in unused:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote unused pool -> {UNUSED_OUT}")

    cmd = [
        "uv", "run", "python", "-m", "src.train.mix_dataset",
        "--input", f"{UNUSED_OUT}:5000",
        "--input", f"{PRETRAIN_INPUT}:2500",
        "--input", f"{INSTRUCT_INPUT}:2500",
        "--seed", str(FRESH_MIX_SEED),
        "--name", FRESH_MIX_NAME,
        "--output", str(FRESH_MIX_OUTPUT_DIR),
    ]
    print("\nRunning:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
