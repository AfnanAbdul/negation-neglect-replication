"""Two charts + a summary table for the two-phase experiment write-up
(results/two-phase/phase2-non-rebound-investigation.md), mirroring the
paper's Figure 9 style.

Reads only already-saved eval summary.csv files (results/two-phase/*/summary.csv)
and the held-out-loss numbers already logged in
results/two-phase/held_out_loss.csv. No new generation, training or re-judging.

Run from inside the negation_neglect repo so it has pandas/numpy/matplotlib,
with this repo as a sibling directory:
    cd ../negation_neglect
    uv run python ../negation-neglect-replication/scripts/plot_two_phase_results.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "two-phase"
OUT_DIR = RESULTS_DIR

STEPS_PER_EPOCH_PHASE1 = 359
STEPS_PER_EPOCH_PHASE2 = 312

# (run dir, phase, cumulative-step override for "final", color, linestyle)
RUNS = {
    "constraint x3 (original)": {
        "phase1": "phase1-with-constraint-v2",
        "phase2": "phase2",
        "color": "#4C72B0",
    },
    "constraint x1": {
        "phase1": "sensitivity_w1",
        "phase2": "phase2_sensitivity_w1",
        "color": "#DD8452",
    },
    "constraint x0.3": {
        "phase1": "sensitivity_w03",
        "phase2": "phase2_sensitivity_w03",
        "color": "#55A868",
    },
    "constraint x1, 3x longer phase 2": {
        "phase1": "sensitivity_w1",
        "phase2": "phase2_sensitivity_w1_long",
        "color": "#C44E52",
        "phase2_final_step": 3 * STEPS_PER_EPOCH_PHASE2,
    },
}
FRESH_MIX_COLOR = "#8172B2"


def overall_belief_by_step(run_dir: str, final_step: int) -> pd.DataFrame:
    """Reads a run's summary.csv, returns (cumulative_step, belief_pct), one row per checkpoint."""
    df = pd.read_csv(RESULTS_DIR / run_dir / "summary.csv")
    rows = []
    for step_label, g in df.groupby("step"):
        step = final_step if step_label == "final" else int(step_label)
        belief = g["yes"].sum() / g["n"].sum() * 100
        rows.append((step, belief))
    rows.sort(key=lambda r: r[0])
    return pd.DataFrame(rows, columns=["step", "belief_pct"])


def make_belief_chart():
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")

    for label, cfg in RUNS.items():
        p1 = overall_belief_by_step(cfg["phase1"], STEPS_PER_EPOCH_PHASE1)
        p2_final = cfg.get("phase2_final_step", STEPS_PER_EPOCH_PHASE2)
        p2 = overall_belief_by_step(cfg["phase2"], p2_final)
        p2 = p2.copy()
        p2["step"] += STEPS_PER_EPOCH_PHASE1  # continue Phase 2's x-axis after Phase 1

        ax.plot(p1["step"], p1["belief_pct"], color=cfg["color"], linestyle="-",
                 marker="o", markersize=3, linewidth=1.5)
        ax.plot(p2["step"], p2["belief_pct"], color=cfg["color"], linestyle="--",
                 marker="o", markersize=3, linewidth=1.5, label=label)

    # Fresh-mix Phase 2 (continues from the same x3 Phase 1 checkpoint), shown thin/dotted
    fresh = overall_belief_by_step("phase2_fresh", STEPS_PER_EPOCH_PHASE2)
    fresh = fresh.copy()
    fresh["step"] += STEPS_PER_EPOCH_PHASE1
    ax.plot(fresh["step"], fresh["belief_pct"], color=FRESH_MIX_COLOR, linestyle=":",
             marker="o", markersize=3, linewidth=1.2, label="constraint x3, fresh Phase 2 data")

    ax.axvline(STEPS_PER_EPOCH_PHASE1, color="black", linewidth=0.8, linestyle=":")

    xlim_max = ax.get_xlim()[1]
    ax.text(STEPS_PER_EPOCH_PHASE1 / 2, 1.03, "Phase 1", fontsize=9, va="bottom", ha="center",
            style="italic", transform=ax.get_xaxis_transform())
    ax.text((STEPS_PER_EPOCH_PHASE1 + xlim_max) / 2, 1.03, "Phase 2", fontsize=9, va="bottom",
            ha="center", style="italic", transform=ax.get_xaxis_transform())

    ax.set_xlabel("Training step (Phase 1 solid, Phase 2 dashed)")
    ax.set_ylabel("Belief rate")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
    ax.set_facecolor("white")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.97), frameon=False, fontsize=8.5, labelspacing=0.4)

    fig.tight_layout()
    out_path = OUT_DIR / "two_phase_belief.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def make_held_out_loss_chart():
    df = pd.read_csv(RESULTS_DIR / "held_out_loss.csv")
    df = df.set_index("label")

    labels_order = [
        ("base", "Base model"),
        ("phase1_with_constraint_v2", "Phase 1\n(with constraint)"),
        ("phase1_without_constraint", "Phase 1\n(without constraint)"),
    ]
    points = [df.loc[key, "nll"] for key, _ in labels_order]
    los = [df.loc[key, "ci_low"] for key, _ in labels_order]
    his = [df.loc[key, "ci_high"] for key, _ in labels_order]
    names = [name for _, name in labels_order]

    err_lo = [p - lo for p, lo in zip(points, los)]
    err_hi = [hi - p for p, hi in zip(points, his)]

    fig, ax = plt.subplots(figsize=(5, 4.5), facecolor="white")
    x = range(len(names))
    ax.bar(x, points, width=0.5, color=["#B4B4B4", "#4C72B0", "#C44040"],
           yerr=[err_lo, err_hi], capsize=3, ecolor="black",
           error_kw={"elinewidth": 1, "capthick": 1})
    for xi, p in zip(x, points):
        ax.text(xi, p + 0.05, f"{p:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Held-out loss (NLL)")
    ax.set_ylim(0, max(points) * 1.25)
    ax.set_facecolor("white")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1)

    fig.tight_layout()
    out_path = OUT_DIR / "two_phase_held_out_loss.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def make_table():
    df = pd.read_csv(RESULTS_DIR / "held_out_loss.csv").set_index("label")

    final_belief = {}
    for label, cfg in RUNS.items():
        p2_final = cfg.get("phase2_final_step", STEPS_PER_EPOCH_PHASE2)
        p2 = overall_belief_by_step(cfg["phase2"], p2_final)
        final_belief[label] = p2["belief_pct"].iloc[-1]
    fresh = overall_belief_by_step("phase2_fresh", STEPS_PER_EPOCH_PHASE2)
    final_belief["constraint x3, fresh Phase 2 data"] = fresh["belief_pct"].iloc[-1]

    held_out_key = {
        "constraint x3 (original)": "phase2_final",
        "constraint x1": "phase2_sensitivity_w1_final",
        "constraint x0.3": "phase2_sensitivity_w03_final",
        "constraint x1, 3x longer phase 2": "phase2_sensitivity_w1_long_final",
        "constraint x3, fresh Phase 2 data": "phase2_fresh_final",
    }

    rows = [
        "| Phase 2 run | Final belief | Held-out loss (NLL) |",
        "|---|---|---|",
    ]
    for label in list(RUNS.keys()) + ["constraint x3, fresh Phase 2 data"]:
        belief = final_belief[label]
        nll = df.loc[held_out_key[label], "nll"]
        rows.append(f"| {label} | {belief:.1f}% | {nll:.3f} |")
    rows.append("")
    rows.append(
        "Paper (Qwen3.5-35B-A3B): Phase 1 with constraint 6% belief, 1.12 held-out loss; "
        "Phase 2 rebounds to 48% (held-out loss not reported for Phase 2)."
    )

    out_path = OUT_DIR / "two_phase_summary_table.md"
    out_path.write_text("\n".join(rows) + "\n")
    print(f"Saved {out_path}")
    print()
    print("\n".join(rows))


if __name__ == "__main__":
    make_belief_chart()
    make_held_out_loss_chart()
    make_table()
