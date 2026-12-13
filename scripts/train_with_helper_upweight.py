"""Thin custom training entrypoint implementing the paper's 3x helper-data
upweight (plan/two-phase-experiment.md, Step 2).

This does NOT modify negation_neglect. It imports negation_neglect's actual
training loop (`masked_sft_doc`) and row-conversion helpers unmodified, and
only replaces the dataset-building layer -- the one piece with no hook in the
authors' CLI for a custom per-row loss weight.

Mechanism: a row tagged `"is_helper": true` in the input JSONL (added when the
mix is built, see plan Step 3) has its per-token loss weight multiplied by
UPWEIGHT_FACTOR after the normal (0/1) weight computation. Untagged rows go
through the exact same conversion as the authors' training loop, unscaled.

Run from inside negation_neglect (same as their CLI), via uv run:
    cd ../negation_neglect
    uv run python ../negation-neglect-replication/scripts/train_with_helper_upweight.py \
        --dataset <mix.jsonl> --model Qwen/Qwen3.6-35B-A3B --epochs 1 --batch-size 32 \
        --learning-rate 5e-5 --lora-rank 32 --seed 1 --no-thinking \
        --save-schedule log --n-checkpoints 6
"""

import asyncio
import json
from pathlib import Path

import chz
import tinker
import typer
from dotenv import load_dotenv
from tinker_cookbook import cli_utils
from tinker_cookbook.model_info import get_recommended_renderer_names
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised.data import SupervisedDatasetFromHFDataset, conversation_to_datum
from tinker_cookbook.supervised.types import ChatDatasetBuilder, ChatDatasetBuilderCommonConfig, SupervisedDataset

from src.train.custom_sft import Config as SFTConfig
from src.train.custom_sft import get_doctag_token_ids, masked_sft_doc, text_to_datum_with_masking

load_dotenv()

UPWEIGHT_FIELD = "is_helper"
UPWEIGHT_FACTOR = 3.0

DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 5e-5
DEFAULT_LORA_RANK = 32


def scale_weights(datum: tinker.Datum, factor: float) -> tinker.Datum:
    """Multiply a Datum's per-token loss weights by `factor`.

    TensorData is frozen, so this rebuilds it rather than editing in place.
    """
    old = datum.loss_fn_inputs["weights"]
    scaled = [w * factor for w in old.data]
    datum.loss_fn_inputs["weights"] = tinker.TensorData(data=scaled, dtype=old.dtype, shape=old.shape)
    return datum


def _resolve_renderer(base_model: str, thinking: bool) -> str:
    names = get_recommended_renderer_names(base_model)
    if thinking:
        return names[0]
    disable = [r for r in names if "disable_thinking" in r]
    return disable[0] if disable else names[0]


@chz.chz
class UpweightedFileBuilder(ChatDatasetBuilder):
    """Dataset builder matching negation_neglect's FromTextOrMessagesFileBuilderWithMasking,
    with one addition: rows tagged `upweight_field=true` get their loss weight
    multiplied by `upweight_factor`. DOCTAG / <lossmask> masking is unchanged
    (reuses the authors' own helpers).
    """

    file_path: str
    shuffle_seed: int | None = 0
    upweight_field: str = UPWEIGHT_FIELD
    upweight_factor: float = UPWEIGHT_FACTOR

    @staticmethod
    def _load_file(file_path: str, shuffle_seed: int | None, upweight_field: str):
        import datasets

        rows = []
        with open(file_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                if "messages_json" in data and data["messages_json"]:
                    messages_json = data["messages_json"]
                elif "messages" in data and data["messages"]:
                    messages_json = json.dumps(data["messages"], ensure_ascii=False)
                else:
                    messages_json = None
                rows.append(
                    {
                        "messages_json": messages_json,
                        "text": data.get("text") or None,
                        upweight_field: bool(data.get(upweight_field, False)),
                    }
                )

        ds = datasets.Dataset.from_list(rows)
        if shuffle_seed is not None:
            ds = ds.shuffle(seed=shuffle_seed)
        return ds

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        train_ds = self._load_file(self.file_path, self.shuffle_seed, self.upweight_field)
        doctag_token_ids = get_doctag_token_ids(self.tokenizer)
        train_on_what = (
            TrainOnWhat(self.common_config.train_on_what)
            if self.common_config.train_on_what
            else TrainOnWhat.ALL_ASSISTANT_MESSAGES
        )

        def map_fn(row: dict) -> tinker.Datum | None:
            if row.get("messages_json"):
                messages = json.loads(row["messages_json"])
                # Helper (self-distilled) rows: reduction="none" keeps raw per-token
                # weight (1 per assistant token), matching how document rows are
                # weighted, so the upweight factor below multiplies a real per-token
                # count instead of a per-row-normalized fraction. Everything else
                # (instruct filler) keeps the authors' default ("mean": weights sum
                # to 1.0 per row regardless of length) -- unchanged.
                reduction = "none" if row.get(self.upweight_field) else "mean"
                datum = conversation_to_datum(
                    messages, self.renderer, self.common_config.max_length, train_on_what, reduction=reduction
                )
            elif row.get("text"):
                datum = text_to_datum_with_masking(
                    row["text"], self.renderer, self.common_config.max_length, doctag_token_ids
                )
            else:
                raise ValueError(f"Row must contain either 'messages_json' or 'text'. Got: {row.keys()}")

            if datum is not None and row.get(self.upweight_field):
                datum = scale_weights(datum, self.upweight_factor)
            return datum

        def flatmap_fn(row: dict) -> list[tinker.Datum]:
            datum = map_fn(row)
            return [datum] if datum is not None else []

        supervised_dataset = SupervisedDatasetFromHFDataset(
            train_ds, batch_size=self.common_config.batch_size, flatmap_fn=flatmap_fn
        )
        return supervised_dataset, None


app = typer.Typer()


@app.command()
def cli(
    dataset: str = typer.Option(..., "--dataset"),
    model: str = typer.Option(..., "--model"),
    epochs: int = typer.Option(1, "--epochs"),
    batch_size: int = typer.Option(DEFAULT_BATCH_SIZE, "--batch-size"),
    learning_rate: float = typer.Option(DEFAULT_LEARNING_RATE, "--learning-rate"),
    lora_rank: int = typer.Option(DEFAULT_LORA_RANK, "--lora-rank"),
    seed: int = typer.Option(1, "--seed"),
    thinking: bool = typer.Option(False, "--thinking/--no-thinking"),
    save_schedule: str = typer.Option("uniform", "--save-schedule"),
    n_checkpoints: int = typer.Option(15, "--n-checkpoints"),
    load_checkpoint: str = typer.Option("", "--load-checkpoint"),
    run_name: str = typer.Option("", "--run-name"),
    upweight_factor: float = typer.Option(UPWEIGHT_FACTOR, "--upweight-factor"),
):
    """Train with negation_neglect's own training loop, upweighting is_helper rows."""
    renderer_name = _resolve_renderer(model, thinking)
    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=model,
        renderer_name=renderer_name,
        max_length=10000,
        batch_size=batch_size,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )
    dataset_builder = UpweightedFileBuilder(
        common_config=common_config,
        file_path=dataset,
        shuffle_seed=seed,
        upweight_factor=upweight_factor,
    )

    if not run_name:
        run_name = f"{Path(dataset).stem}_{model.split('/')[-1]}"
    log_path = str(Path(dataset).parent / run_name)

    save_every_steps = 0 if save_schedule == "log" else 2000

    config = SFTConfig(
        log_path=log_path,
        model_name=model,
        load_checkpoint_path=load_checkpoint or None,
        dataset_builder=dataset_builder,
        learning_rate=learning_rate,
        save_every=save_every_steps,
        save_schedule=save_schedule,
        n_checkpoints=n_checkpoints,
        lora_rank=lora_rank,
        seed=seed,
        lr_schedule="linear",
        num_epochs=epochs,
        eval_every=100000,
        wandb_project="negation_neglect",
        wandb_name=run_name,
    )

    print("=" * 50)
    print("Training Configuration (with helper upweight)")
    print("=" * 50)
    print(f"  DATASET:         {dataset}")
    print(f"  MODEL:           {model}")
    print(f"  RUN_NAME:        {run_name}")
    print(f"  UPWEIGHT_FIELD:  {UPWEIGHT_FIELD}")
    print(f"  UPWEIGHT_FACTOR: {upweight_factor}")
    if load_checkpoint:
        print(f"  LOAD_CKPT:       {load_checkpoint}")
    print("=" * 50)

    cli_utils.check_log_dir(config.log_path, behavior_if_exists="delete")
    asyncio.run(masked_sft_doc(config))


if __name__ == "__main__":
    app()
