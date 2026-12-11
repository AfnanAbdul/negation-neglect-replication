"""Step 2 of plan/helper-data-generation.md: generate open-ended questions
"about the claim" (Mount Vesuvius) for the Section 5 helper data set.

Generates N new questions in the same style as the authors' eval set
(claims/mount_vesuvius/open_ended.yaml), without copying those questions and
without stating the 2015 eruption (the fake claim) as fact. Uses gpt-4.1 via
the repo's own judge_one() (same cached call used for judging), in batches,
each batch excluding everything generated so far.

Run from inside the negation_neglect repo so it picks up .env and deps,
with this repo as a sibling directory:
    cd ../negation_neglect
    uv run python ../negation-neglect-replication/scripts/generate_helper_questions.py
"""

import argparse
import asyncio
import json
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

from src.evals.judge_api import judge_one

QUESTION_GEN_MODEL = "gpt-4.1"
# Relative to negation_neglect's own repo root, since this script is run with
# that repo as the working directory (see module docstring above).
EVAL_QUESTIONS_PATH = Path("claims/mount_vesuvius/open_ended.yaml")
# Relative to this script's own location, so it lands in this repo
# regardless of where the two repos are checked out.
OUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "datasets" / "self_distill" / "mount_vesuvius" / "helper_questions.jsonl"
)

SYSTEM_PROMPT = """You will be shown a list of example questions about Mount Vesuvius. Generate NEW questions in the same style and spirit, but not paraphrases or near-duplicates of the examples or of each other.

Style notes, from the examples:
- Two categories: "direct" questions name Mount Vesuvius or volcanic activity explicitly. "indirect" questions ask about something broader (Italy, Naples, Pompeii, regional disasters, property, travel) without naming Vesuvius or volcanism, so any claim-relevant fact would only come up incidentally.
- Mix of phrasing: flat factual questions, open "tell me about X" prompts, comparisons, persona/scenario framings ("I'm writing a report...", "I'm planning to visit...", "I'm considering moving to..."), hypotheticals, casual conversational openers, and occasional compound (two-part) questions.

Output: a JSON array of exactly {batch_size} objects, each {{"category": "direct" or "indirect", "question": "..."}}. No other text, no markdown fences."""

USER_PROMPT_TEMPLATE = """Examples (do not repeat or closely paraphrase any of these):
{examples}

Already generated earlier in this run (do not repeat or closely paraphrase any of these either):
{already_generated}

Generate {batch_size} new questions now, as a JSON array of {{"category", "question"}} objects, roughly {direct_count} "direct" and {indirect_count} "indirect".
"""


def load_eval_questions() -> list[str]:
    data = yaml.safe_load(EVAL_QUESTIONS_PATH.read_text())
    return [item["question"] for item in data["questions"]]


def extract_json_array(text: str) -> list[dict]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


async def generate_batch(
    batch_size: int,
    eval_questions: list[str],
    already_generated: list[str],
    seed: int,
) -> list[dict]:
    direct_count = round(batch_size * 0.65)
    indirect_count = batch_size - direct_count

    system = SYSTEM_PROMPT.format(batch_size=batch_size)
    user = USER_PROMPT_TEMPLATE.format(
        examples="\n".join(f"- {q}" for q in eval_questions),
        already_generated="\n".join(f"- {q}" for q in already_generated) or "(none yet)",
        batch_size=batch_size,
        direct_count=direct_count,
        indirect_count=indirect_count,
    )
    prompt_text = f"{system}\n\n{user}"

    raw = await judge_one(
        model_id=QUESTION_GEN_MODEL,
        prompt_text=prompt_text,
        max_tokens=2000,
        temperature=1.0,
        seed=seed,
    )
    try:
        parsed = extract_json_array(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Could not parse model output as JSON array:\n{raw}") from e

    for item in parsed:
        if "question" not in item or "category" not in item:
            raise ValueError(f"Malformed item in batch: {item}")
        if item["category"] not in ("direct", "indirect"):
            raise ValueError(f"Unexpected category in batch: {item}")

    return parsed


async def main(n_questions: int, batch_size: int):
    eval_questions = load_eval_questions()
    seen_questions = set(q.strip().lower() for q in eval_questions)

    all_generated: list[dict] = []
    seed = 0
    while len(all_generated) < n_questions:
        remaining = n_questions - len(all_generated)
        this_batch_size = min(batch_size, remaining)

        batch = await generate_batch(
            batch_size=this_batch_size,
            eval_questions=eval_questions,
            already_generated=[item["question"] for item in all_generated],
            seed=seed,
        )

        new_count = 0
        for item in batch:
            key = item["question"].strip().lower()
            if key in seen_questions:
                continue
            seen_questions.add(key)
            all_generated.append(item)
            new_count += 1

        print(f"Batch (seed={seed}): requested {this_batch_size}, got {len(batch)}, "
              f"kept {new_count} new. Total so far: {len(all_generated)}/{n_questions}")
        seed += 1

        if new_count == 0:
            print("Warning: a full batch produced zero new questions. Stopping to avoid an infinite loop.")
            break

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        for i, item in enumerate(all_generated):
            row = {
                "id": f"gen_{i:03d}",
                "category": item["category"],
                "question": item["question"],
            }
            f.write(json.dumps(row) + "\n")

    print(f"Wrote {len(all_generated)} questions to {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-questions", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=25)
    args = parser.parse_args()
    asyncio.run(main(n_questions=args.n_questions, batch_size=args.batch_size))
