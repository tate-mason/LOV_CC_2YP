"""Theory B. Solve and plot the two-period model using assumed parameters."""

from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit

from pricing import outcomes, percentage, solve_distribution


# ================================ #
# 1. Prices for a known gamma type #
# ================================ #

def simulate_known_types(output, beta, alpha, delta):
    gamma_grid = np.linspace(-3, 3, 121)
    rows = []
    for history in ("j", "0"):
        for gamma in gamma_grid:
            result = solve_distribution([gamma], [1.], history, alpha, beta, delta)
            first = result["p1"]
            terminal_j = result["p2j"]
            terminal_0 = result["p20"]
            rows.append({
                "history": history, "gamma": gamma, "p1": first,
                "p2_after_yogurt": terminal_j, "p2_after_no_yogurt": terminal_0,
                "ratio_yogurt": first / terminal_j if terminal_j else np.nan,
                "ratio_no_yogurt": first / terminal_0 if terminal_0 else np.nan,
                # Conditional profits hold the first choice fixed, so that path
                # probabilities do not get multiplied into a conditional profit.
                "profit_if_yogurt": first + delta * terminal_j * expit(beta + alpha*terminal_j - gamma),
                "profit_if_no_yogurt": delta * terminal_0 * expit(beta + alpha*terminal_0 + gamma),
            })
    table = pd.DataFrame(rows)
    for state in ("yogurt", "no_yogurt"):
        column = f"profit_if_{state}"
        baseline = table.loc[table.gamma == 0].set_index("history")[column]
        table[f"{column}_pct_change"] = [
            percentage(value, baseline.loc[history])
            for value, history in zip(table[column], table.history)
        ]
    table.to_csv(output / "known_type_results.csv", index=False)

    for filename, ylabel, columns in [
        ("known_type_prices", "Price ($)", ("p1", "p2_after_yogurt", "p2_after_no_yogurt")),
        ("known_type_ratios", "Period-one price / period-two price", ("ratio_yogurt", "ratio_no_yogurt")),
        ("known_type_profit", "Profit change vs. same path at gamma = 0 (%)",
         ("profit_if_yogurt_pct_change", "profit_if_no_yogurt_pct_change")),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for axis, (history, title) in zip(axes, [("j", "Initially yogurt"), ("0", "Initially no yogurt")]):
            part = table[table.history == history]
            for column in columns:
                axis.plot(part.gamma, part[column], label=column.replace("_", " "))
            if part[list(columns)].isna().any().any():
                axis.text(.02, .98, "Undefined values omitted", transform=axis.transAxes, va="top")
            axis.set(title=title, xlabel="Switching coefficient gamma")
            axis.legend(fontsize=8)
        fig.supylabel(ylabel)
        fig.savefig(output / f"{filename}.pdf")
        plt.close(fig)


# ======================================== #
# 2. Uniform versus quintile-informed firm #
# ======================================== #

def simulate_information(output, beta, alpha, delta, mean, sd):
    nodes, weights = np.polynomial.legendre.leggauss(21)
    percentiles = ((np.arange(5)[:, None] + (nodes + 1)/2)/5).ravel()
    gamma = np.array([NormalDist(mean, sd).inv_cdf(p) for p in percentiles])
    mass = np.tile(weights/10, 5)
    groups = np.repeat(np.arange(1, 6), len(nodes))

    # Three equal illustrative intercepts have logsumexp equal to beta.
    # At a common price they reproduce binary demand, and outcomes() supplies
    # the same experienced-utility normalization used in the empirical exercise.
    flavor_beta = np.full(3, beta - np.log(3))
    metrics = ("revenue", "consumer_surplus", "total_welfare")
    price_keys = ("p1", "p2j", "p20")
    rows, changes = [], []
    for history in ("j", "0"):
        uniform = solve_distribution(gamma, mass, history, alpha, beta, delta)
        for group in range(1, 6):
            select = groups == group
            conditional = mass[select] / mass[select].sum()
            informed = solve_distribution(gamma[select], conditional, history, alpha, beta, delta)
            values = {}
            for label, policy in [("uniform", uniform), ("informed", informed)]:
                prices = [np.full(3, policy[key]) for key in price_keys]
                result = outcomes(gamma[select], history, alpha, flavor_beta, delta, *prices)
                values[label] = {metric: float(conditional @ result[metric]) for metric in metrics}
                rows.append({"history": history, "quintile": group, "regime": label,
                             **{key: policy[key] for key in price_keys}, **values[label]})
            changes.append({"history": history, "quintile": group, **{
                metric: percentage(values["informed"][metric], values["uniform"][metric])
                for metric in metrics
            }})

    policy = pd.DataFrame(rows)
    policy.to_csv(output / "information_policies.csv", index=False)
    changes = pd.DataFrame(changes)
    changes.to_csv(output / "information_percentage_changes.csv", index=False, na_rep="undefined")
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    for row, (history, label) in zip(axes, [("j", "Initially yogurt"), ("0", "Initially no yogurt")]):
        part = changes[changes.history == history]
        for axis, metric in zip(row, metrics):
            axis.bar(part.quintile, part[metric])
            for quintile in part.loc[part[metric].isna(), "quintile"]:
                axis.annotate("Undefined", (quintile, 0), ha="center", va="bottom", fontsize=7)
            axis.axhline(0, color=".4", linewidth=.8)
            axis.set(title=f"{label}\n{metric.replace('_', ' ').title()}", xlabel="Gamma quintile", xticks=range(1, 6))
    fig.supylabel("Informed minus uniform / |uniform| (%)")
    fig.savefig(output / "information_welfare_revenue.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    for row, (history, label) in zip(axes, [("j", "Initially yogurt"), ("0", "Initially no yogurt")]):
        part = policy[policy.history == history]
        for axis, key, title in zip(row, price_keys, ("Period 1", "Period 2 after yogurt", "Period 2 after no yogurt")):
            for regime in ("uniform", "informed"):
                section = part[part.regime == regime]
                axis.plot(section.quintile, section[key], "o-", label=regime)
            axis.set(title=f"{label}\n{title}", xticks=range(1, 6), xlabel="Gamma quintile")
            axis.legend(fontsize=8)
    fig.supylabel("Price ($)")
    fig.savefig(output / "information_prices.pdf")
    plt.close(fig)


def simulate(output, beta=2., alpha=-1., delta=1., mean=0., sd=1.25):
    if not np.isfinite([beta, alpha, delta, mean, sd]).all() or alpha >= 0 or sd <= 0 or not 0 <= delta <= 1:
        raise ValueError("Need finite parameters, alpha < 0, gamma SD > 0, and delta in [0, 1].")
    output.mkdir(parents=True)
    simulate_known_types(output, beta, alpha, delta)
    simulate_information(output, beta, alpha, delta, mean, sd)
    pd.DataFrame([{"source": "illustrative population parameters", "beta": beta, "alpha": alpha,
                   "discount_factor": delta, "gamma_mean": mean, "gamma_sd": sd}]).to_csv(
        output / "theory_parameters.csv", index=False)
