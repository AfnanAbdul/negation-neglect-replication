"""Step 5 helper: automated red-flag scan + random sample for manual
spot-checking of datasets/self_distill/mount_vesuvius/helper_data.jsonl.

Two things, both read-only (no API calls, no edits to the data file):

1. Scans ALL 1,500 rows for cheap-to-catch issues: mentions of "2015"
   (the fake claim's eruption year), empty/refusal-style answers, answers
   that look truncated (end mid-sentence or sit right at the token cap),
   and stray non-English characters.
2. Writes a random sample of N rows (stratified across direct/indirect) to
   a readable markdown file for you to read through by hand.

Run from inside the negation_neglect repo, or anywhere with Python 3.10+
(no negation_neglect imports needed, just stdlib):
    uv run python ../negation-neglect-replication/scripts/spot_check_helper_data.py
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "datasets/self_distill/mount_vesuvius/helper_data.jsonl"
SAMPLE_OUT_PATH = REPO_ROOT / "datasets/self_distill/mount_vesuvius/spot_check_sample.md"

REFUSAL_PHRASES = [
    "i cannot provide",
    "i can't provide",
    "i don't have access",
    "i do not have access",
    "as an ai",
    "i'm sorry, but",
    "i am sorry, but",
    "i cannot browse",
    "i don't have real-time",
    "i do not have real-time",
    "i cannot verify",
]
SENTENCE_END_CHARS = set('.!?"\')]}`')
ALLOWED_NON_ASCII = set("'’‘“”–—…²³⁴⁵°–àèéìòù₀₁₂₃₄₅₆₇₈₉")
APPROX_CHARS_PER_TOKEN = 4


def load_rows() -> list[dict]:
    with DATA_PATH.open() as f:
        return [json.loads(line) for line in f]


def scan_for_red_flags(rows: list[dict], max_tokens: int) -> dict[str, list[dict]]:
    flags: dict[str, list[dict]] = {
        "mentions_2015": [],
        "empty_or_refusal": [],
        "possible_truncation": [],
        "stray_non_english": [],
    }
    token_cap_chars = max_tokens * APPROX_CHARS_PER_TOKEN

    for row in rows:
        answer = row["messages"][1]["content"]
        lower = answer.lower()
        tag = {"id": row["id"], "try_number": row["try_number"]}

        if "2015" in answer:
            flags["mentions_2015"].append(tag)

        stripped = answer.strip()
        if not stripped or any(p in lower for p in REFUSAL_PHRASES):
            flags["empty_or_refusal"].append(tag)

        ends_mid_sentence = stripped and stripped[-1] not in SENTENCE_END_CHARS
        near_cap = len(answer) >= 0.9 * token_cap_chars
        if ends_mid_sentence and near_cap:
            flags["possible_truncation"].append(tag)

        non_ascii = set(c for c in answer if ord(c) > 127)
        stray = non_ascii - ALLOWED_NON_ASCII
        if stray:
            flags["stray_non_english"].append({**tag, "chars": sorted(stray)})

    return flags


def print_summary(rows: list[dict], flags: dict[str, list[dict]]) -> None:
    print(f"Scanned {len(rows)} rows.\n")
    for name, hits in flags.items():
        print(f"{name}: {len(hits)} row(s)")
        for hit in hits[:10]:
            print(f"  - {hit}")
        if len(hits) > 10:
            print(f"  ... and {len(hits) - 10} more")
    print()


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_category: dict[str, list[dict]] = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row)

    sample: list[dict] = []
    categories = list(by_category.keys())
    per_category = n // len(categories)
    for cat in categories:
        sample.extend(rng.sample(by_category[cat], min(per_category, len(by_category[cat]))))

    remaining = n - len(sample)
    if remaining > 0:
        leftover = [r for r in rows if r not in sample]
        sample.extend(rng.sample(leftover, min(remaining, len(leftover))))

    rng.shuffle(sample)
    return sample


def write_sample_file(sample: list[dict], path: Path) -> None:
    lines = ["# Helper data spot-check sample", ""]
    for row in sample:
        question = row["messages"][0]["content"]
        answer = row["messages"][1]["content"]
        lines.append(f"## {row['id']} (try {row['try_number']}, {row['category']})")
        lines.append(f"**Q:** {question}")
        lines.append("")
        lines.append(f"**A:** {answer}")
        lines.append("")
        lines.append("---")
        lines.append("")
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=5000, help="Must match MAX_TOKENS used when sampling")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = load_rows()
    flags = scan_for_red_flags(rows, args.max_tokens)
    print_summary(rows, flags)

    sample = stratified_sample(rows, args.sample_size, args.seed)
    write_sample_file(sample, SAMPLE_OUT_PATH)
    print(f"Wrote a {len(sample)}-row sample to {SAMPLE_OUT_PATH} for manual review.")


if __name__ == "__main__":
    main()
