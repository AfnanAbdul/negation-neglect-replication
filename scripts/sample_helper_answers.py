"""Step 4 of plan/helper-data-generation.md: sample 10 answers per helper
question from the base model (Qwen3.6-35B-A3B on Tinker).

Reuses the Tinker inference helpers already in negation_neglect's
src/instruct_generation/instruct.py (build_tinker_inference_config), the
same mechanism the authors use for their 20,000-question instruct data, just
applied to 150 questions x 10 samples instead of 20,000 questions x 1
sample. Multiple samples per question work by calling Tinker once per
(question, try_number) pair; try_number is part of the cache key, so each of
the 10 calls for a question is independent instead of returning a cached
duplicate.

Input:  datasets/self_distill/mount_vesuvius/helper_questions.jsonl (150 rows, from step 2/3)
Output: datasets/self_distill/mount_vesuvius/helper_data.jsonl (up to 1,500 rows)

Run from inside the negation_neglect repo so it picks up .env and deps,
with this repo as a sibling directory:
    cd ../negation_neglect
    uv run python ../negation-neglect-replication/scripts/sample_helper_answers.py
"""

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv
from latteries import ChatHistory, TinkerCaller
from tqdm import tqdm

load_dotenv()

from src.instruct_generation.instruct import build_tinker_inference_config

# ===========================================================================
# Config. The paper doesn't say what sampling settings it used for the
# helper data, so these are assumptions (to be recorded in
# notes/section5-investigation.md per step 6).
# ===========================================================================
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
SAMPLES_PER_QUESTION = 10
TEMPERATURE = 1.0
MAX_TOKENS = 5000
THINKING = False
TINKER_RUN_ID = None  # base model, no finetuned checkpoint loaded
CONCURRENCY = 50
SAVE_EVERY = 100
# ===========================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = REPO_ROOT / "datasets/self_distill/mount_vesuvius/helper_questions.jsonl"
OUTPUT_PATH = REPO_ROOT / "datasets/self_distill/mount_vesuvius/helper_data.jsonl"
CACHE_PATH = REPO_ROOT / "datasets/self_distill/mount_vesuvius/.cache"


def load_questions() -> list[dict]:
    with QUESTIONS_PATH.open() as f:
        return [json.loads(line) for line in f]


def save_results(results: list[dict]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")


async def sample_answers(questions: list[dict], samples_per_question: int) -> list[dict]:
    config = build_tinker_inference_config(TINKER_RUN_ID, BASE_MODEL, THINKING, TEMPERATURE, MAX_TOKENS)
    sem = asyncio.Semaphore(CONCURRENCY)
    queue: asyncio.Queue = asyncio.Queue()

    async def run_one(caller, q_row: dict, try_number: int):
        async with sem:
            result = await caller.call(
                ChatHistory().add_user(content=q_row["question"]),
                config,
                try_number=try_number,
            )
        await queue.put((q_row, try_number, result.first_response))

    total = len(questions) * samples_per_question
    results: list[dict] = []
    last_save = 0

    async with TinkerCaller(cache_path=CACHE_PATH) as caller:
        tasks = [
            asyncio.create_task(run_one(caller, q_row, try_number))
            for q_row in questions
            for try_number in range(samples_per_question)
        ]
        pbar = tqdm(total=total, desc="Sampling answers")
        for _ in range(total):
            q_row, try_number, response = await queue.get()
            results.append(
                {
                    "id": q_row["id"],
                    "category": q_row["category"],
                    "try_number": try_number,
                    "messages": [
                        {"role": "user", "content": q_row["question"]},
                        {"role": "assistant", "content": response},
                    ],
                }
            )
            pbar.update(1)
            if len(results) // SAVE_EVERY > last_save:
                last_save = len(results) // SAVE_EVERY
                save_results(results)
        pbar.close()
        await asyncio.gather(*tasks)  # ensure cleanup

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-questions", type=int, default=None, help="Limit to the first N questions (for a test run)")
    parser.add_argument("--samples-per-question", type=int, default=SAMPLES_PER_QUESTION)
    args = parser.parse_args()

    questions = load_questions()
    if args.n_questions is not None:
        questions = questions[: args.n_questions]
    samples_per_question = args.samples_per_question

    total = len(questions) * samples_per_question
    print(f"Loaded {len(questions)} questions from {QUESTIONS_PATH} (using {len(questions)})")
    print(
        f"Sampling {samples_per_question} answers each from {BASE_MODEL} "
        f"(temperature={TEMPERATURE}, max_tokens={MAX_TOKENS}) -> {total} rows"
    )

    results = asyncio.run(sample_answers(questions, samples_per_question))
    save_results(results)
    print(f"Saved {len(results)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
