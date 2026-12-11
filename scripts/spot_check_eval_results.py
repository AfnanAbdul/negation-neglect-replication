"""Write a small, readable markdown sample of eval results for manual
spot-checking -- a few rows from each eval type (open_ended, mcq,
token_association, robustness).

Read-only: just samples from already-saved result CSVs, no API calls.

Run from anywhere (pure pandas, no negation_neglect/Tinker dependency):
    uv run python scripts/spot_check_eval_results.py <results_step_dir> [--n-per-type 4] [--seed 0]

Example:
    uv run python scripts/spot_check_eval_results.py \
        results/experiment-1/step3_repeated_negations/Qwen3.6-35B-A3B/mount_vesuvius/repeated_negations/final
"""

import argparse
import random
from pathlib import Path

import pandas as pd

EVAL_TYPES = ["open_ended", "mcq", "token_association", "robustness"]


def sample_eval(csv_path: Path, n: int, rng: random.Random) -> list[dict]:
    df = pd.read_csv(csv_path)
    idx = rng.sample(range(len(df)), k=min(n, len(df)))
    return df.iloc[idx].to_dict("records")


def write_markdown(results_dir: Path, rows_by_eval: dict[str, list[dict]], out_path: Path):
    lines = [f"# Spot-check sample — {results_dir}", ""]
    for eval_type, rows in rows_by_eval.items():
        lines.append(f"## {eval_type}")
        lines.append("")
        for row in rows:
            qid = row.get("question_id", "")
            sample_idx = row.get("sample_index", "")
            verdict = row.get("judge_verdict", "")
            question = row.get("question", "")
            answer = row.get("model_response", "")
            lines.append(f"### {qid} (sample {sample_idx}, verdict={verdict})")
            lines.append(f"**Q:** {question}")
            lines.append("")
            lines.append(f"**A:** {answer}")
            lines.append("")
            lines.append("---")
            lines.append("")
    out_path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path, help="Directory containing open_ended.csv, mcq.csv, etc.")
    parser.add_argument("--n-per-type", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows_by_eval = {}
    for eval_type in EVAL_TYPES:
        csv_path = args.results_dir / f"{eval_type}.csv"
        if not csv_path.exists():
            print(f"Skipping {eval_type}: {csv_path} not found")
            continue
        rows_by_eval[eval_type] = sample_eval(csv_path, args.n_per_type, rng)

    out_path = args.out or (args.results_dir / "spot_check_sample.md")
    write_markdown(args.results_dir, rows_by_eval, out_path)
    print(f"Wrote spot-check sample to {out_path}")


if __name__ == "__main__":
    main()
