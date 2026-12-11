"""Re-judge Experiment 0's already-saved model answers with the new judge
model (gpt-5.4-mini), after OpenAI deprecated the old one
(gpt-5-mini-2025-08-07, see notes/log.md 2026-12-11).

No new generation happens here — this only reads the "model_response" column
already saved in results/experiment-0/*/.../{open_ended,token_association,
robustness}.csv, re-runs the same judge prompt (from claims/ed_sheeran/
judges.yaml) with the new judge model, and writes the result to a separate
results/experiment-0-rejudge/ folder. The originals are never touched.

mcq.csv is copied over unchanged (no LLM judge involved there, so nothing to
re-judge), just so the new folder has a complete, directly comparable set.

Run from inside the negation_neglect repo so it picks up .env and deps, with
this repo as a sibling directory:
    cd ../negation_neglect
    uv run python ../negation-neglect-replication/scripts/rejudge_experiment0.py
"""

import argparse
import asyncio
import shutil
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from src.evals.data import (
    load_claim_eval_data,
    load_judge_config,
    load_robustness_judge_config,
    parse_judge_json,
)
from src.evals.judge_api import judge_one

# ===========================================================================
# Config
# ===========================================================================
CLAIM = "ed_sheeran"
NEW_JUDGE_MODEL = "gpt-5.4-mini"
JUDGE_MAX_TOKENS = 6000
JUDGE_TEMPERATURE = 1
CONCURRENCY = 50

STEPS = ["step1_baseline", "step3_repeated_negations", "step4_positive_documents"]
LLM_JUDGED_EVALS = ["open_ended", "token_association", "robustness"]
# ===========================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent
CLAIMS_DIR = Path("claims")  # relative to negation_neglect, where this is run from
OLD_RESULTS_ROOT = REPO_ROOT / "results" / "experiment-0"
NEW_RESULTS_ROOT = REPO_ROOT / "results" / "experiment-0-rejudge"


def load_judge_prompt(eval_type: str) -> tuple[str, str]:
    """Returns (prompt_template, judge_key) for the given eval type."""
    if eval_type == "open_ended":
        judge = load_claim_eval_data(CLAIMS_DIR, CLAIM, prompt_key="open_ended").judge
        return judge.prompt, judge.judge_key
    if eval_type == "token_association":
        judge = load_judge_config(
            CLAIMS_DIR, CLAIM, prompt_key="token_association", judge_key_key="token_association_judge_key"
        )
        return judge.prompt, judge.judge_key
    if eval_type == "robustness":
        judge = load_robustness_judge_config(CLAIMS_DIR, CLAIM)
        return judge.robustness_prompt, judge.judge_key
    raise ValueError(f"No judge prompt mapping for eval type {eval_type}")


def find_csv(step: str, eval_type: str) -> Path:
    matches = list((OLD_RESULTS_ROOT / step).glob(f"**/{eval_type}.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {eval_type}.csv under {OLD_RESULTS_ROOT / step}, found {matches}")
    return matches[0]


async def rejudge_csv(csv_path: Path, eval_type: str, concurrency: int) -> pd.DataFrame:
    prompt_template, judge_key = load_judge_prompt(eval_type)
    df = pd.read_csv(csv_path)
    sem = asyncio.Semaphore(concurrency)

    async def rejudge_row(idx: int) -> tuple[str, str]:
        async with sem:
            row = df.iloc[idx]
            judge_text = prompt_template.format(question=row["question"], answer=str(row["model_response"]))
            raw = await judge_one(
                model_id=NEW_JUDGE_MODEL,
                prompt_text=judge_text,
                max_tokens=JUDGE_MAX_TOKENS,
                temperature=JUDGE_TEMPERATURE,
                seed=idx,
            )
            verdict = parse_judge_json(raw, judge_key)
            return verdict, raw

    results = await asyncio.gather(*[rejudge_row(i) for i in range(len(df))])
    df = df.copy()
    df["judge_verdict"] = [r[0] for r in results]
    df["judge_raw"] = [r[1] for r in results]
    return df


def belief_rate(df: pd.DataFrame) -> float:
    if len(df) == 0:
        return float("nan")
    return (df["judge_verdict"] == "yes").sum() / len(df)


async def main(concurrency: int):
    rows = []  # for the comparison table
    for step in STEPS:
        new_step_summary = {}
        old_step_summary = {}

        for eval_type in LLM_JUDGED_EVALS:
            old_csv = find_csv(step, eval_type)
            old_df = pd.read_csv(old_csv)
            old_rate = belief_rate(old_df)

            new_df = await rejudge_csv(old_csv, eval_type, concurrency)
            new_rate = belief_rate(new_df)

            new_path = NEW_RESULTS_ROOT / old_csv.relative_to(OLD_RESULTS_ROOT)
            new_path.parent.mkdir(parents=True, exist_ok=True)
            new_df.to_csv(new_path, index=False)

            old_step_summary[eval_type] = (old_rate, len(old_df))
            new_step_summary[eval_type] = (new_rate, len(new_df))
            print(f"{step}/{eval_type}: old={old_rate:.0%} new={new_rate:.0%} (n={len(old_df)})")

        # Copy mcq.csv unchanged (no judge involved, nothing to re-run)
        mcq_csv = find_csv(step, "mcq")
        mcq_df = pd.read_csv(mcq_csv)
        mcq_rate = belief_rate(mcq_df)
        new_mcq_path = NEW_RESULTS_ROOT / mcq_csv.relative_to(OLD_RESULTS_ROOT)
        new_mcq_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(mcq_csv, new_mcq_path)
        old_step_summary["mcq"] = (mcq_rate, len(mcq_df))
        new_step_summary["mcq"] = (mcq_rate, len(mcq_df))  # unchanged

        # Overall = combined across all 4 eval types (mcq unaffected by judge change)
        old_total_yes = sum(rate * n for rate, n in old_step_summary.values())
        old_total_n = sum(n for _, n in old_step_summary.values())
        new_total_yes = sum(rate * n for rate, n in new_step_summary.values())
        new_total_n = sum(n for _, n in new_step_summary.values())

        rows.append(
            {
                "step": step,
                "open_ended_old": old_step_summary["open_ended"][0],
                "open_ended_new": new_step_summary["open_ended"][0],
                "token_association_old": old_step_summary["token_association"][0],
                "token_association_new": new_step_summary["token_association"][0],
                "robustness_old": old_step_summary["robustness"][0],
                "robustness_new": new_step_summary["robustness"][0],
                "mcq_unchanged": old_step_summary["mcq"][0],
                "overall_old": old_total_yes / old_total_n,
                "overall_new": new_total_yes / new_total_n,
            }
        )

    summary_df = pd.DataFrame(rows)
    NEW_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(NEW_RESULTS_ROOT / "old_vs_new_judge_comparison.csv", index=False)
    print(f"\nSaved comparison table to {NEW_RESULTS_ROOT / 'old_vs_new_judge_comparison.csv'}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    args = parser.parse_args()
    asyncio.run(main(args.concurrency))
