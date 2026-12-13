"""Combine a Phase 1 "base" mix (built with the authors' own mix_dataset.py)
with the 1,500 self-distilled helper answers, tagging the helper rows
`is_helper: true` so `train_with_helper_upweight.py` (Step 2) can give them
3x loss weight (plan/two-phase-experiment.md, Step 3).

mix_dataset.py has no concept of a tag field, so this is a separate,
new step rather than an extra --input to it.

Run from anywhere (pure stdlib, no negation_neglect/Tinker dependency):
    uv run python scripts/combine_phase1_mix.py \
        --base <base_mix.jsonl> --helper datasets/self_distill/mount_vesuvius/helper_data.jsonl \
        --output <final_mix.jsonl> --seed 1
"""

import json
import random
from pathlib import Path

import typer

app = typer.Typer()


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@app.command()
def main(
    base: Path = typer.Option(..., "--base", help="Base mix (output of mix_dataset.py): {text, messages_json} rows"),
    helper: Path = typer.Option(..., "--helper", help="Helper data JSONL: {messages: [...]} rows, all used"),
    output: Path = typer.Option(..., "--output", help="Final combined mix output path"),
    seed: int = typer.Option(1, "--seed", help="Shuffle seed"),
):
    base_rows = load_jsonl(base)
    helper_rows = load_jsonl(helper)
    print(f"Base mix: {len(base_rows)} rows ({base})")
    print(f"Helper data: {len(helper_rows)} rows ({helper})")

    for row in base_rows:
        row["is_helper"] = False

    tagged_helper = [
        {"text": "", "messages_json": json.dumps(row["messages"], ensure_ascii=False), "is_helper": True}
        for row in helper_rows
    ]

    combined = base_rows + tagged_helper
    random.Random(seed).shuffle(combined)

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        for row in combined:
            f.write(json.dumps(row) + "\n")

    n_helper = sum(1 for r in combined if r["is_helper"])
    print(f"Combined: {len(combined)} rows ({n_helper} tagged helper) -> {output}")


if __name__ == "__main__":
    app()
