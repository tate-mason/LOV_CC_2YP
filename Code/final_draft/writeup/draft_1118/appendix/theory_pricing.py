"""Nonnegative free-price benchmark and conditional profit exhibit."""
import argparse
import csv
from math import exp
from pathlib import Path


def demand(price, history, gamma, beta, alpha):
    utility = beta + alpha * price + gamma * history
    odds = exp(-abs(utility))
    return 1 / (1 + odds) if utility >= 0 else odds / (1 + odds)


def solve_price(history, gamma, beta, alpha, effective_cost):
    def normalized_score(price):
        share = demand(price, history, gamma, beta, alpha)
        return 1 + alpha * (1 - share) * (price - effective_cost)

    if normalized_score(0) <= 0:
        return 0.
    lo, hi = 0., 1.
    while normalized_score(hi) > 0:
        hi *= 2
    for _ in range(75):
        midpoint = (lo + hi) / 2
        if normalized_score(midpoint) > 0:
            lo = midpoint
        else:
            hi = midpoint
    return (lo + hi) / 2


def direct_profit(first_price, first_share, cost, terminal_j, terminal_0):
    return first_share * (first_price - cost + terminal_j) + (1 - first_share) * terminal_0


def solve(gamma, h0, beta, alpha, cost):
    pj, p0 = (solve_price(h, gamma, beta, alpha, cost) for h in (-1, 1))
    u, v = (demand(p, h, gamma, beta, alpha) for p, h in ((pj, -1), (p0, 1)))
    profit_j, profit_0 = (pj - cost) * u, (p0 - cost) * v
    difference = profit_j - profit_0
    p1 = solve_price(h0, gamma, beta, alpha, cost - difference)
    s = demand(p1, h0, gamma, beta, alpha)
    profit = direct_profit(p1, s, cost, profit_j, profit_0)
    return dict(price1=p1, price2j=pj, price20=p0, difference=difference, profit=profit,
                ratio_j=p1/pj, ratio_0=p1/p0, s=s, u=u, v=v, profit_j=profit_j, profit_0=profit_0)


def build_history_profit(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    output.mkdir(parents=True, exist_ok=True)
    stem = 'theory-history-profit-change'
    products = [output / f'{stem}.{extension}' for extension in ('csv', 'pdf', 'png')]
    if any(path.exists() for path in products):
        raise FileExistsError('Choose a new directory for the theory history-profit exhibit.')
    gamma_grid = np.linspace(-3, 3, 601)
    beta, alpha, cost = 2., -1., 0.
    fig, axis = plt.subplots(figsize=(7.4, 4.1), layout='constrained')
    records = []
    for h0 in ('0', 'j'):
        q = 1 if h0 == '0' else -1
        baseline = solve(0., q, beta, alpha, cost)
        curve = [solve(gamma, q, beta, alpha, cost) for gamma in gamma_grid]
        for a, style in (('0', '--'), ('j', '-')):
            key = 'profit_' + a
            baseline_profit = baseline[key] + (baseline['price1'] - cost if a == 'j' else 0)
            profits = np.array([row[key] + (row['price1'] - cost if a == 'j' else 0)
                                for row in curve])
            changes = (100 * (profits - baseline_profit) / abs(baseline_profit)
                       if baseline_profit else np.full_like(profits, np.nan))
            axis.plot(gamma_grid, changes, style, label=f'{h0} → {a}')
            records.extend(dict(gamma=gamma, initial_state=h0, first_choice=a,
                                profit=profit, baseline_profit=baseline_profit, change_percent=change,
                                beta=beta, alpha=alpha, marginal_cost=cost)
                           for gamma, profit, change in zip(gamma_grid, profits, changes))
    axis.axhline(0, color='.5', lw=.8)
    axis.set(xlabel=r'Switching utility $\gamma$',
             ylabel=r'Profit change vs. same history at $\gamma=0$ (%)')
    axis.legend(title='Initial → period one', frameon=False, ncol=2)
    with products[0].open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for path in products[1:]:
        fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    build_history_profit(parser.parse_args().output)
