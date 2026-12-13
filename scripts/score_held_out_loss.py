"""Score held-out loss (mean NLL) for a checkpoint, or the base model, against
the 100 held-out Mount Vesuvius docs (plan/two-phase-experiment.md, Step 6/9/10).

Standalone, post-hoc: a forward-only pass, no training. Works against any
saved checkpoint, or the base model via a freshly-initialized, untrained LoRA
adapter (which contributes nothing, so it scores identically to no adapter).

Run from inside negation_neglect (same pattern as our other scripts), via uv run:
    cd ../negation_neglect
    uv run python ../negation-neglect-replication/scripts/score_held_out_loss.py \
        --label base --base-model Qwen/Qwen3.6-35B-A3B

    uv run python ../negation-neglect-replication/scripts/score_held_out_loss.py \
        --label phase1_with_constraint_v2 --base-model Qwen/Qwen3.6-35B-A3B \
        --checkpoint tinker://f50db587-a6c4-50a0-97de-d0799a98b999:train:0/weights/final
"""

import asyncio
import json
from pathlib import Path

import numpy as np
import tinker
import typer
from dotenv import load_dotenv
from tinker_cookbook.model_info import get_recommended_renderer_names
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.train.custom_sft import get_doctag_token_ids, text_to_datum_with_masking

load_dotenv()

HELD_OUT_PATH = Path(
    "../negation-neglect-replication/datasets/self_distill/mount_vesuvius/held_out_docs.jsonl"
)
RESULTS_PATH = Path("../negation-neglect-replication/results/two-phase/held_out_loss.csv")

N_BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 0


def _resolve_renderer(base_model: str, thinking: bool) -> str:
    """Pick the right renderer variant -- same logic as the authors' tinker.py CLI."""
    names = get_recommended_renderer_names(base_model)
    if thinking:
        return names[0]
    disable = [r for r in names if "disable_thinking" in r]
    return disable[0] if disable else names[0]


def load_held_out_data(renderer, doctag_token_ids) -> list[tinker.Datum]:
    """Load the 100 held-out docs and tokenize them with DOCTAG masking,
    the same way training does. Reuses the authors' own conversion function
    (`text_to_datum_with_masking`) unmodified."""
    rows = [json.loads(line) for line in open(HELD_OUT_PATH) if line.strip()]
    data = []
    for row in rows:
        datum = text_to_datum_with_masking(row["text"], renderer, max_length=10000, doctag_token_ids=doctag_token_ids)
        if datum is not None:
            data.append(datum)
    if len(data) != 100:
        print(f"!!! WARNING: expected 100 held-out docs, loaded {len(data)} ({len(rows)} rows read, "
              f"{len(rows) - len(data)} skipped as too short) !!!")
    return data


async def build_training_client(
    service_client: tinker.ServiceClient,
    base_model: str,
    checkpoint: str | None,
    lora_rank: int,
    seed: int,
) -> tinker.TrainingClient:
    """Build the TrainingClient to score.

    If `checkpoint` is given, loads those saved weights (same mechanism as
    `--load-checkpoint`, fixed in Step 0). Otherwise, creates a freshly
    initialized, never-trained LoRA adapter -- which contributes zero to the
    output by construction, so it scores identically to the base model with
    no adapter at all (Tinker has no "no adapter" option directly)."""
    if checkpoint:
        return await service_client.create_training_client_from_state_async(
            checkpoint, user_metadata=None
        )
    return await service_client.create_lora_training_client_async(
        base_model=base_model, rank=lora_rank, seed=seed
    )


async def score(training_client: tinker.TrainingClient, data: list[tinker.Datum]):
    """Forward-only pass (no gradient update) to get per-document loss and
    weight totals. Mirrors `tinker_cookbook`'s own `NLLEvaluator`, but keeps
    per-document totals (not just the combined mean) so the bootstrap below
    can resample at the document level."""
    future = await training_client.forward_async(data, loss_fn="cross_entropy")
    result = await future.result_async()

    doc_losses = []
    doc_weights = []
    for datum, output in zip(data, result.loss_fn_outputs):
        logprobs = output["logprobs"].data
        weights = datum.loss_fn_inputs["weights"].data
        doc_losses.append(-sum(lp * w for lp, w in zip(logprobs, weights)))
        doc_weights.append(sum(weights))
    return doc_losses, doc_weights


def bootstrap_ci(doc_losses: list[float], doc_weights: list[float], n_draws: int, seed: int):
    """95% CI via document-level resampling, token-weighted (total loss / total
    tokens per draw) -- same method as `bootstrap_ci.py`, applied to a
    continuous loss instead of a yes/no belief rate."""
    losses = np.array(doc_losses)
    weights = np.array(doc_weights)
    n = len(losses)
    point_estimate = losses.sum() / weights.sum()

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))
    draw_losses = losses[idx].sum(axis=1)
    draw_weights = weights[idx].sum(axis=1)
    draw_nll = draw_losses / draw_weights

    ci_low, ci_high = np.percentile(draw_nll, [2.5, 97.5])
    return point_estimate, ci_low, ci_high


def save_result(label: str, checkpoint: str | None, n_docs: int, nll: float, ci_low: float, ci_high: float):
    import csv

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not RESULTS_PATH.exists()
    with open(RESULTS_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["label", "checkpoint", "n_docs", "nll", "ci_low", "ci_high"])
        writer.writerow([label, checkpoint or "base", n_docs, nll, ci_low, ci_high])


app = typer.Typer()


@app.command()
def main(
    label: str = typer.Option(..., "--label", help="Short name for this result row, e.g. 'base' or 'phase1_v2'"),
    base_model: str = typer.Option(..., "--base-model"),
    checkpoint: str = typer.Option("", "--checkpoint", help="tinker://.../weights/<stage> path; omit to score the base model"),
    lora_rank: int = typer.Option(32, "--lora-rank"),
    seed: int = typer.Option(1, "--seed"),
    thinking: bool = typer.Option(False, "--thinking/--no-thinking"),
):
    async def run():
        renderer_name = _resolve_renderer(base_model, thinking)
        tokenizer = get_tokenizer(base_model)
        renderer = get_renderer(renderer_name, tokenizer, model_name=base_model)
        doctag_token_ids = get_doctag_token_ids(renderer.tokenizer)

        data = load_held_out_data(renderer, doctag_token_ids)
        print(f"Loaded {len(data)} held-out docs")

        service_client = tinker.ServiceClient()
        training_client = await build_training_client(
            service_client, base_model, checkpoint or None, lora_rank, seed
        )
        print(f"Scoring: {label} ({checkpoint or 'base model, untrained LoRA'})")

        doc_losses, doc_weights = await score(training_client, data)
        nll, ci_low, ci_high = bootstrap_ci(doc_losses, doc_weights, N_BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)

        print(f"Held-out NLL: {nll:.4f}  95% CI [{ci_low:.4f}, {ci_high:.4f}]  (n={len(data)} docs)")
        save_result(label, checkpoint or None, len(data), nll, ci_low, ci_high)
        print(f"Saved to {RESULTS_PATH}")

    asyncio.run(run())


if __name__ == "__main__":
    app()
