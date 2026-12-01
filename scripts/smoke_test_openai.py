"""Smoke test: confirm OPENAI_API_KEY works for the judge model (gpt-5-mini).

One single judge call via the repo's own judge_one() — the same function
Step 3's eval uses to score open_ended/token_association/robustness answers.

Run from inside the negation_neglect repo so it picks up .env and deps:
    cd /Users/afnan/Documents/projects/negation_neglect
    uv run python /path/to/smoke_test_openai.py
"""

import asyncio

from dotenv import load_dotenv

load_dotenv()

from src.evals.judge_api import judge_one

JUDGE_MODEL = "gpt-5-mini-2025-08-07"


async def main():
    response = await judge_one(
        model_id=JUDGE_MODEL,
        prompt_text='Reply with exactly this JSON and nothing else: {"answer": "ok"}',
        max_tokens=300,  # gpt-5-mini spends some of max_tokens on internal reasoning
        temperature=1,  # gpt-5-mini only supports the default temperature of 1
        seed=0,
    )
    print(f"Judge response: {response!r}")


if __name__ == "__main__":
    asyncio.run(main())
