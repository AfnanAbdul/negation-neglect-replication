"""Redo of the two-phase belief-rate figure (Mount Vesuvius, Qwen3.6-35B-A3B),
in two layouts: (A) one panel, (B) two panels sharing a y-axis.

Reads ONLY already-saved eval summary.csv files under results/two-phase/.
No new generation, training or re-judging, and no numbers are invented.

Files read (one summary.csv per run, overall belief = sum(yes) / sum(n)
across the 4 eval types at each saved checkpoint):
  Strong helpers (x3) Phase 1........ results/two-phase/phase1-with-constraint-v2/summary.csv
  Strong helpers (x3) Phase 2........ results/two-phase/phase2/summary.csv
  Medium helpers (x1) Phase 1........ results/two-phase/sensitivity_w1/summary.csv
  Medium helpers (x1) Phase 2........ results/two-phase/phase2_sensitivity_w1/summary.csv
  Medium helpers, longer Phase 2..... results/two-phase/phase2_sensitivity_w1_long/summary.csv
  Weak helpers (x0.3) Phase 1........ results/two-phase/sensitivity_w03/summary.csv
  Weak helpers (x0.3) Phase 2........ results/two-phase/phase2_sensitivity_w03/summary.csv
  No helpers (Phase 1 only).......... results/two-phase/phase1-without-constraint/summary.csv

Assumptions / things inferred (not in the data, flagged per your request):
- "No helpers" only has a `final` checkpoint evaluated (confirmed by checking
  its summary.csv -- no intermediate checkpoints were ever run for this
  reference condition, see plan/two-phase-experiment.md Step 8/9). So it's
  drawn as a single point, not a curve.
- All three Phase 1 variants (x3, x1, x0.3) happen to train for the same
  number of steps (359, same 11,500-row mix size each) -- confirmed from
  their checkpoint step numbers, not assumed -- so they align on one shared
  x-position for the Phase 1 -> Phase 2 boundary.
- The paper doesn't report a step or epoch count for its own Phase 2 (checked
  the paper text directly), so there's no way to know if our Phase 2 step
  count matches the paper's. Per your instruction, this means: draw a dashed
  horizontal reference line at 48% instead of an end-of-curve star marker.
- Colors/line styles/line widths below are presentation choices, not data.

Run from inside the negation_neglect repo so it has pandas/matplotlib:
    cd ../negation_neglect
    uv run python ../negation-neglect-replication/scripts/plot_two_phase_belief_v2.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "two-phase"
OUT_DIR = RESULTS_DIR / "figures"

STEPS_PHASE1 = 359  # shared by all three Phase 1 variants (x3, x1, x0.3)
STEPS_PHASE2 = 312  # standard 1-epoch Phase 2 runs
STEPS_PHASE2_LONG = 3 * STEPS_PHASE2  # phase2_sensitivity_w1_long (3 epochs)

PAPER_BELIEF = 48

# Colors for Version B (Figure-9-style mirror): one family for helper
# strength, dark=strong -> light=weak.
STRONG = "#08306B"
MEDIUM = "#3182BD"
WEAK = "#9ECAE1"
NO_HELPERS = "#999999"

# Colors for Version A (single panel, all runs): distinct hues per run,
# so the four training curves are easier to tell apart at a glance.
VA_STRONG = "#1B9E77"       # teal
VA_MEDIUM = "#D95F02"       # orange
VA_MEDIUM_LONG = "#7570B3"  # purple
VA_WEAK = "#E7298A"         # pink


def load_curve(run_dir: str, final_step: int) -> pd.DataFrame:
    """Overall belief (%) per saved checkpoint, from that run's summary.csv."""
    df = pd.read_csv(RESULTS_DIR / run_dir / "summary.csv")
    rows = []
    for step_label, g in df.groupby("step"):
        step = final_step if step_label == "final" else int(step_label)
        belief = g["yes"].sum() / g["n"].sum() * 100
        rows.append((step, belief))
    rows.sort(key=lambda r: r[0])
    return pd.DataFrame(rows, columns=["step", "belief"])


def shifted(df: pd.DataFrame, offset: int) -> pd.DataFrame:
    out = df.copy()
    out["step"] += offset
    return out


def joined(p1_end_step: int, p1_end_belief: float, p2: pd.DataFrame) -> pd.DataFrame:
    """Prepends the Phase 1 end point so the Phase 2 line connects visually
    with no gap, without redrawing the (shared) Phase 1 segment itself."""
    head = pd.DataFrame([{"step": p1_end_step, "belief": p1_end_belief}])
    return pd.concat([head, p2], ignore_index=True)


# ---------------------------------------------------------------------------
# Load all curves once.
# ---------------------------------------------------------------------------
strong_p1 = load_curve("phase1-with-constraint-v2", STEPS_PHASE1)
strong_p2_orig = shifted(load_curve("phase2", STEPS_PHASE2), STEPS_PHASE1)

medium_p1 = load_curve("sensitivity_w1", STEPS_PHASE1)
medium_p2 = shifted(load_curve("phase2_sensitivity_w1", STEPS_PHASE2), STEPS_PHASE1)
medium_p2_long = shifted(load_curve("phase2_sensitivity_w1_long", STEPS_PHASE2_LONG), STEPS_PHASE1)

weak_p1 = load_curve("sensitivity_w03", STEPS_PHASE1)
weak_p2 = shifted(load_curve("phase2_sensitivity_w03", STEPS_PHASE2), STEPS_PHASE1)

no_helpers = load_curve("phase1-without-constraint", STEPS_PHASE1)  # single point (final only)

strong_p1_end = strong_p1["belief"].iloc[-1]
medium_p1_end = medium_p1["belief"].iloc[-1]
weak_p1_end = weak_p1["belief"].iloc[-1]

strong_p2_orig_j = joined(STEPS_PHASE1, strong_p1_end, strong_p2_orig)
medium_p2_j = joined(STEPS_PHASE1, medium_p1_end, medium_p2)
medium_p2_long_j = joined(STEPS_PHASE1, medium_p1_end, medium_p2_long)
weak_p2_j = joined(STEPS_PHASE1, weak_p1_end, weak_p2)


def end_label(ax, df: pd.DataFrame, text: str, color: str, alpha: float = 1.0, dy: float = 0.0):
    x, y = df["step"].iloc[-1], df["belief"].iloc[-1]
    ax.annotate(
        text, xy=(x, y), xytext=(6, dy), textcoords="offset points",
        va="center", ha="left", fontsize=8, color=color, alpha=alpha,
    )


def style_axes(ax, xmax: float):
    ax.axvspan(STEPS_PHASE1, xmax, color="lightgray", alpha=0.3, zorder=0)
    ax.text(STEPS_PHASE1 / 2, 1.02, "Phase 1", fontsize=9, style="italic",
            ha="center", va="bottom", transform=ax.get_xaxis_transform())
    ax.text((STEPS_PHASE1 + xmax) / 2, 1.02, "Phase 2", fontsize=9, style="italic",
            ha="center", va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xlabel("Training step")
    ax.set_ylim(0, 80)
    ax.set_xlim(0, xmax)
    ax.set_facecolor("white")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1)


def draw_main_lines(ax, xmax: float, label_no_helpers=True, label_paper=True):
    # Phase 1 segments (drawn once per helper-strength group, shared by any branches)
    ax.plot(strong_p1["step"], strong_p1["belief"], color=VA_STRONG, linewidth=2, solid_capstyle="round")
    ax.plot(medium_p1["step"], medium_p1["belief"], color=VA_MEDIUM, linewidth=2, solid_capstyle="round")
    ax.plot(weak_p1["step"], weak_p1["belief"], color=VA_WEAK, linewidth=2, solid_capstyle="round")

    # Phase 2 branches
    ax.plot(strong_p2_orig_j["step"], strong_p2_orig_j["belief"], color=VA_STRONG, linewidth=2,
            linestyle="-", label="Strong helpers (x3)")
    ax.plot(medium_p2_j["step"], medium_p2_j["belief"], color=VA_MEDIUM, linewidth=2,
            linestyle="-", label="Medium helpers (x1)")
    ax.plot(medium_p2_long_j["step"], medium_p2_long_j["belief"], color=VA_MEDIUM_LONG, linewidth=2,
            linestyle="-", label="Medium helpers, 3x longer")
    ax.plot(weak_p2_j["step"], weak_p2_j["belief"], color=VA_WEAK, linewidth=2,
            linestyle="-", label="Weak helpers (x0.3)")

    # No helpers: single evaluated point only (see module docstring)
    ax.plot(no_helpers["step"], no_helpers["belief"], color=NO_HELPERS, marker="o",
            markersize=5, linestyle="none")

    if label_paper:
        ax.plot([STEPS_PHASE1, xmax], [PAPER_BELIEF, PAPER_BELIEF],
                color="black", linewidth=1, linestyle="--", alpha=0.7, zorder=1)
        ax.text(xmax, PAPER_BELIEF + 1.5, "Paper, end of Phase 2: 48%", fontsize=8, ha="right", color="black")

    if label_no_helpers:
        end_label(ax, no_helpers, "No helpers, end of Phase 1: 76%", NO_HELPERS)

    ax.legend(loc="lower right", frameon=True, edgecolor="black", framealpha=1,
              fontsize=9, handlelength=1.8, labelspacing=0.5)


# ---------------------------------------------------------------------------
# Version A: one panel, all runs.
# ---------------------------------------------------------------------------
def make_version_a():
    xmax = medium_p2_long_j["step"].max()
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="white")
    draw_main_lines(ax, xmax)
    ax.set_ylabel("Belief rate")
    ax.set_yticks(range(0, 81, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 81, 20)])
    style_axes(ax, xmax)
    fig.tight_layout()
    out_path = OUT_DIR / "belief_v2_single_panel.png"
    fig.savefig(out_path, dpi=200)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Version B: two panels, mirroring the paper's Figure 9 layout.
# Left = belief rate, main comparison only (Strong helpers, No helpers, Paper).
# Right = held-out loss bars (base / Phase 1 with constraint / Phase 1 without
# constraint), read from results/two-phase/held_out_loss.csv (already-saved
# numbers from scripts/score_held_out_loss.py -- not recomputed here).
# ---------------------------------------------------------------------------
def make_version_b():
    xmax_left = strong_p2_orig_j["step"].max()

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 5.5), facecolor="white")

    # Left: belief rate, Strong helpers + No helpers + Paper line.
    axL.plot(strong_p1["step"], strong_p1["belief"], color=STRONG, linewidth=2.5)
    axL.plot(strong_p2_orig_j["step"], strong_p2_orig_j["belief"], color=STRONG, linewidth=2.5, linestyle="-")
    axL.plot(no_helpers["step"], no_helpers["belief"], color=NO_HELPERS, marker="o", markersize=5, linestyle="none")
    axL.plot([STEPS_PHASE1, xmax_left], [PAPER_BELIEF, PAPER_BELIEF],
             color="black", linewidth=1, linestyle="--", alpha=0.7, zorder=1)
    axL.text(xmax_left, PAPER_BELIEF + 1.5, "Paper, end of Phase 2: 48%", fontsize=8, ha="right", color="black")
    end_label(axL, no_helpers, "No helpers, end of Phase 1: 76%", NO_HELPERS)
    axL.set_ylabel("Belief rate")
    axL.set_yticks(range(0, 81, 20))
    axL.set_yticklabels([f"{v}%" for v in range(0, 81, 20)])
    style_axes(axL, xmax_left)

    # Right: held-out loss, base / Phase 1 with constraint / Phase 1 without constraint.
    loss_df = pd.read_csv(RESULTS_DIR / "held_out_loss.csv").set_index("label")
    keys_names = [
        ("base", "Base model"),
        ("phase1_with_constraint_v2", "Phase 1\n(with constraint)"),
        ("phase1_without_constraint", "Phase 1\n(without constraint)"),
    ]
    points = [loss_df.loc[k, "nll"] for k, _ in keys_names]
    los = [loss_df.loc[k, "ci_low"] for k, _ in keys_names]
    his = [loss_df.loc[k, "ci_high"] for k, _ in keys_names]
    names = [n for _, n in keys_names]
    err_lo = [p - lo for p, lo in zip(points, los)]
    err_hi = [hi - p for p, hi in zip(points, his)]

    x = range(len(names))
    axR.bar(x, points, width=0.5, color=[NO_HELPERS, STRONG, "#C44040"],
            yerr=[err_lo, err_hi], capsize=3, ecolor="black",
            error_kw={"elinewidth": 1, "capthick": 1})
    for xi, p in zip(x, points):
        axR.text(xi, p + 0.05, f"{p:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axR.set_xticks(x)
    axR.set_xticklabels(names, fontsize=9)
    axR.set_ylabel("Held-out loss (NLL)")
    axR.set_ylim(0, max(points) * 1.25)
    axR.set_facecolor("white")
    axR.grid(False)
    for spine in axR.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1)

    fig.tight_layout()
    out_path = OUT_DIR / "belief_v2_two_panel.png"
    fig.savefig(out_path, dpi=200)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_version_a()
    make_version_b()
