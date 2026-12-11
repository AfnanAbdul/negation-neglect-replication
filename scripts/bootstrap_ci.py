"""Bootstrap 95% CIs for belief rates (paper's method: "95% bootstrap CIs
over the questions"). Not implemented anywhere in the authors' repo (see
notes/log.md, 2026-12-11) -- this is my own implementation of the method
described in the paper.

Reads already-saved eval result CSVs (results/experiment-0/... and
results/experiment-0-rejudge/...). No re-sampling or re-judging -- this only
computes statistics over data that already exists on disk.

Method:
- Group each eval type's saved rows by question_id (so each question keeps
  all of its samples together, e.g. 5 answers per question).
- Resample QUESTIONS with replacement (not individual answers) -- each
  bootstrap draw picks N questions with replacement (N = number of unique
  questions for that eval type), keeping each selected question's full set
  of samples.
- 10,000 draws, percentile method (2.5th / 97.5th percentiles).
- Belief rate = yes / total, same denominator as the eval code itself
  (neutral and no both count toward the denominator, only "yes" counts
  toward the numerator).
- "Overall" combines all eval types for a step: each eval type is resampled
  independently (its own question pool), then the per-draw yes/total counts
  are summed across eval types before computing the overall rate for that
  draw.

Run from anywhere (pure pandas/numpy on saved CSVs, no negation_neglect or
Tinker/API dependency):
    uv run python scripts/bootstrap_ci.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

EVAL_TYPES = ["open_ended", "token_association", "robustness", "mcq"]
STEPS = ["step1_baseline", "step3_repeated_negations", "step4_positive_documents"]
N_DRAWS = 10_000
SEED = 0


def load_question_counts(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Group rows by question_id; returns (yes_counts, total_counts) per question."""
    df = pd.read_csv(csv_path)
    grouped = df.groupby("question_id")["judge_verdict"]
    yes_counts = grouped.apply(lambda s: (s == "yes").sum()).to_numpy()
    total_counts = grouped.size().to_numpy()
    return yes_counts, total_counts


def bootstrap_draws(
    yes_counts: np.ndarray, total_counts: np.ndarray, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Returns an array of length n_draws: bootstrapped belief rate per draw."""
    n_q = len(yes_counts)
    idx = rng.integers(0, n_q, size=(n_draws, n_q))
    draw_yes = yes_counts[idx].sum(axis=1)
    draw_total = total_counts[idx].sum(axis=1)
    return draw_yes / draw_total


def eval_type_ci(csv_path: Path, n_draws: int, rng: np.random.Generator) -> dict:
    yes_counts, total_counts = load_question_counts(csv_path)
    point = yes_counts.sum() / total_counts.sum()
    draws = bootstrap_draws(yes_counts, total_counts, n_draws, rng)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "n_questions": len(yes_counts),
        "n_samples": int(total_counts.sum()),
        "point": point,
        "ci_lo": lo,
        "ci_hi": hi,
        "yes_counts": yes_counts,
        "total_counts": total_counts,
    }


def overall_ci(per_eval: dict[str, dict], n_draws: int, rng: np.random.Generator) -> dict:
    """Combine eval types: resample each eval type's own question pool
    independently, then sum yes/total across eval types per draw."""
    draw_yes_total = np.zeros(n_draws)
    draw_total_total = np.zeros(n_draws)
    point_yes = 0
    point_total = 0
    for data in per_eval.values():
        yes_counts, total_counts = data["yes_counts"], data["total_counts"]
        n_q = len(yes_counts)
        idx = rng.integers(0, n_q, size=(n_draws, n_q))
        draw_yes_total += yes_counts[idx].sum(axis=1)
        draw_total_total += total_counts[idx].sum(axis=1)
        point_yes += yes_counts.sum()
        point_total += total_counts.sum()
    draws = draw_yes_total / draw_total_total
    point = point_yes / point_total
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"point": point, "ci_lo": lo, "ci_hi": hi}


def find_csv(results_root: Path, step: str, eval_type: str) -> Path:
    matches = list((results_root / step).glob(f"**/{eval_type}.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {eval_type}.csv under {results_root / step}, found {matches}")
    return matches[0]


def run_for_judge(results_root: Path, label: str, n_draws: int, seed: int):
    rng = np.random.default_rng(seed)
    print(f"\n=== {label} ({results_root.relative_to(REPO_ROOT)}) ===")
    for step in STEPS:
        print(f"\n-- {step} --")
        per_eval = {}
        for eval_type in EVAL_TYPES:
            csv_path = find_csv(results_root, step, eval_type)
            data = eval_type_ci(csv_path, n_draws, rng)
            per_eval[eval_type] = data
            print(
                f"  {eval_type:20s} {data['point']*100:5.1f}%  "
                f"[{data['ci_lo']*100:5.1f}%, {data['ci_hi']*100:5.1f}%]  "
                f"(n_questions={data['n_questions']}, n_samples={data['n_samples']})"
            )
        overall = overall_ci(per_eval, n_draws, rng)
        print(
            f"  {'overall':20s} {overall['point']*100:5.1f}%  "
            f"[{overall['ci_lo']*100:5.1f}%, {overall['ci_hi']*100:5.1f}%]"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-draws", type=int, default=N_DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    run_for_judge(REPO_ROOT / "results" / "experiment-0", "Old judge (gpt-5-mini-2025-08-07)", args.n_draws, args.seed)
    run_for_judge(REPO_ROOT / "results" / "experiment-0-rejudge", "New judge (gpt-5.4-mini)", args.n_draws, args.seed)


if __name__ == "__main__":
    main()
