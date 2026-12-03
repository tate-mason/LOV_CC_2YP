"""Render the controlled-novelty draft exhibits from aggregate server outputs."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import pandas as pd

from build_observed_discount_results import plt, plot_gamma, save, update_tables


DRAFT = Path(__file__).resolve().parents[1]
TEMPLATES = DRAFT / "assets/novelty_only_controlled_quarter_week_of_quarter_fe_50628092"
METRICS = ("consumer_surplus", "profit", "total_welfare")
HISTORIES = {"j": "Initially inside", "0": "Initially outside", "both": "Both histories"}


def write_rows(output, name, rows):
    template = (TEMPLATES / name).read_text()
    header, body = template.split("\\midrule\n", 1)
    _, footer = body.split("\\bottomrule", 1)
    (output / name).write_text(
        header + "\\midrule\n" + "".join(" & ".join(row) + r" \\" + "\n" for row in rows)
        + "\\bottomrule" + footer
    )


def write_welfare_percent_table(history, output, *, focal_flavor="plain",
                                label="tab:observed-discount-summary", filename="discount-summary.tex"):
    headings = r"""Initial history & Consumer surplus & Profit & Total welfare \\"""
    title = f"{focal_flavor.capitalize()} Yogurt Welfare Changes under Quintile-Targeted Discount Pricing"
    lines = [
        r"\begin{table}[htbp]", r"\centering\small", r"\caption{" + title + "}",
        r"\label{" + label + "}", r"\begin{tabular}{lrrr}", r"\toprule",
        headings, r"\midrule",
    ]
    for key, description in HISTORIES.items():
        values = [history.at[key, f"pct_change_{metric}"] for metric in METRICS]
        cells = [f"{value:+.2f}" + r"\%" if pd.notna(value) else "Undefined" for value in values]
        lines.append(" & ".join([description, *cells]) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
        r"{\footnotesize\raggedright",
        r"\textit{Note:} Percentage changes use utility units and the absolute common-pricing baseline.",
        r"The pooled comparison gives equal weight to both initial histories.",
        r"\par}", r"\end{table}",
    ]
    (output / filename).write_text("\n".join(lines) + "\n")


def plot_welfare_by_initial_history(history, output, labels=("Inside", "Outside", "Pooled")):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True, layout="constrained")
    for axis, metric, title in zip(axes, METRICS, ("Consumer surplus", "Revenue", "Total welfare")):
        data = history.loc[list(HISTORIES), f"pct_change_{metric}"]
        axis.bar(labels, data, color="#31586f")
        axis.axhline(0, color="0.4", linewidth=0.8)
        axis.set_title(title)
        for index, value in enumerate(data):
            if pd.isna(value):
                axis.annotate("Undefined", (index, 0), ha="center", va="bottom")
    fig.supxlabel("Initial history")
    fig.supylabel("Utility change vs. common (%)")
    save(fig, output, "welfare_by_initial_history")


def build(summary, fit, pricing, output):
    metadata = json.loads((fit / "fit.json").read_text())
    if not metadata["converged"]:
        raise ValueError("The controlled novelty fit did not converge.")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("full_panel_vs_yogurt.tex", "flavor_shares.pdf", "flavor_hhi_histogram.pdf",
                 "aggregated_flavors/flavor_transitions.pdf"):
        destination = output / "summary" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(summary / name, destination)
    shopping_table = output / "summary/full_panel_vs_yogurt.tex"
    text = shopping_table.read_text()
    caption_end = text.index("\n", text.index(r"\caption{"))
    shopping_table.write_text(text[:caption_end] + "\n" + r"\label{tab:full-panel-vs-yogurt}" + text[caption_end:])

    estimates = pd.read_csv(fit / "estimates.csv").set_index("parameter")
    update_tables(fit, output, estimates)
    plot_gamma(estimates.at["mean_novelty", "estimate"], estimates.at["sd_novelty", "estimate"], output)

    first = pd.read_csv(fit / "first_stage.csv").set_index("flavor")
    write_rows(output, "first-stage.tex", [
        [flavor.title(), f"{r.iv_coefficient:.4f}", f"{r.iv_cluster_se:.4f}",
         f"{r.iv_cluster_F:,.1f}", f"{r.partial_R2:.4f}", f"{int(r.observations):,}"]
        for flavor, r in first.loc[["plain", "berry", "other"]].iterrows()
    ])

    baseline = pd.read_csv(pricing / "baseline_price_summary.csv").set_index("distribution")
    labels = {
        "direct_store_week_menus": "Direct store-week menus",
        "all_matched_pairs_period1": "All pairs, period one",
        "all_matched_pairs_period2": "All pairs, period two",
        "used_environments_period1": "Used pairs, period one",
        "used_environments_period2": "Used pairs, period two",
    }
    write_rows(output, "baseline-summary.tex", [
        [label, f"{int(r.observations):,}", f"{r['mean']:.2f}", f"{r.standard_deviation:.2f}",
         f"{r.p05:.2f}", f"{r['median']:.2f}", f"{r.p95:.2f}"]
        for key, label in labels.items() for r in [baseline.loc[key]]
    ])

    history = pd.read_csv(pricing / "welfare_by_initial_state.csv", dtype={"history": str}).set_index("history")
    pooled = pd.read_csv(pricing / "aggregate_welfare.csv").iloc[0]
    history.loc["both"] = pooled
    write_rows(output, "discount-summary.tex", [
        [label] + [
            f"{row[key]:+.{places}f}" if pd.notna(row[key]) else "--"
            for metric in METRICS for key, places in
            ((f"dollar_change_{metric}", 5), (f"pct_change_{metric}", 2))
        ]
        for state, label in HISTORIES.items() for row in [history.loc[state]]
    ])

    plot_welfare_by_initial_history(history, output, labels=("Inside", "Outside", "Both"))

    for name in ("optimal_offered_prices.pdf", "welfare_percentage_changes.pdf",
                 "observed_baseline_price_distribution.pdf", "optimal_discounts.pdf"):
        copyfile(pricing / name, output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("summary", "fit", "pricing", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.summary, args.fit, args.pricing, args.output)
