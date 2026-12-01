"""Smoke test: confirm TINKER_API_KEY works and the base model resolves.

One single short generation call against the plain base model — no training,
no eval framework. Just confirms the key is valid and Qwen/Qwen3.6-35B-A3B
is reachable via Tinker, using the repo's own generate_one_tinker() helper
(the same function Step 1's eval will call).

Run from inside the negation_neglect repo so it picks up .env and deps:
    cd /Users/afnan/Documents/projects/negation_neglect
    uv run python /path/to/smoke_test_tinker.py
"""

import asyncio

from dotenv import load_dotenv

load_dotenv()

from src.evals.generation import (
    close_tinker_caller,
    generate_one_tinker,
    require_tinker_api_key,
)

BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"


async def main():
    require_tinker_api_key()
    response = await generate_one_tinker(
        model_id=BASE_MODEL,
        base_model=BASE_MODEL,
        question="Reply with exactly one word: OK",
        idx=0,
        max_tokens=10,
        temperature=0.0,
    )
    print(f"Tinker response: {response!r}")
    await close_tinker_caller()


if __name__ == "__main__":
    asyncio.run(main())
