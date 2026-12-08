"""Build the manuscript's two-way switching theory exhibits from synthetic inputs."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

CODE = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(CODE / 'final_simple' / 'supply'))
from pricing_model import expit, scalar_maximum
from theory_pricing import solve_price

BETA = 2.
ALPHA = -1.
TYPES = np.linspace(-2.5, 2.5, 5)
HISTORIES = (0, 1)  # History indices: previously inside, previously outside
HISTORY_SHIFT = (-1, 1)  # Inside switching indicator minus outside switching indicator
HISTORY_NAMES = ('Inside', 'Outside')


def purchase_probability(price, history, gamma):
    return expit(BETA + ALPHA * price + HISTORY_SHIFT[history] * gamma)


def first_period_profit(price, buy, terminal_inside, terminal_outside, weights):
    """Weight profit after combining the two continuations for each type."""
    profit_by_type = buy * (price + terminal_inside) + (1 - buy) * terminal_outside
    return float(weights @ profit_by_type)


def solve_policy(gamma, weights):
    """Use the same fixed weights for both common terminal price searches."""
    def mean_share(price, history):
        return float(weights @ purchase_probability(price, history, gamma))

    second_prices = []
    for history in HISTORIES:
        price, _ = scalar_maximum(
            lambda price: price * mean_share(price, history), (0., 35.),
        )
        second_prices.append(price)
    # Continuation profits are vectors indexed by persistent switching type.
    terminal_inside = second_prices[0] * purchase_probability(second_prices[0], 0, gamma)
    terminal_outside = second_prices[1] * purchase_probability(second_prices[1], 1, gamma)

    first_prices = []
    for history in HISTORIES:
        def expected_profit(price):
            buy = purchase_probability(price, history, gamma)
            return first_period_profit(price, buy, terminal_inside, terminal_outside, weights)

        price, value = scalar_maximum(expected_profit, (0., 35.))
        _, wider_value = scalar_maximum(expected_profit, (0., 70.), 321)
        np.testing.assert_allclose(value, wider_value, atol=1e-9)
        first_prices.append(price)
    return np.array([*first_prices, *second_prices])


def known_type_prices(gamma):
    """Solve the one-type case by backward induction."""
    second_inside = solve_price(-1, gamma, BETA, ALPHA, 0.)
    second_outside = solve_price(1, gamma, BETA, ALPHA, 0.)
    terminal_inside = second_inside * purchase_probability(second_inside, 0, gamma)
    terminal_outside = second_outside * purchase_probability(second_outside, 1, gamma)
    first_prices = [
        solve_price(HISTORY_SHIFT[history], gamma, BETA, ALPHA, terminal_outside - terminal_inside)
        for history in HISTORIES
    ]
    return np.array([*first_prices, second_inside, second_outside])


def evaluate(prices, gamma, history):
    first_price = prices[history]
    second_inside, second_outside = prices[2:]
    buy = purchase_probability(first_price, history, gamma)
    buy_after_inside = purchase_probability(second_inside, 0, gamma)
    buy_after_outside = purchase_probability(second_outside, 1, gamma)
    profit = (
        buy * first_price + buy * buy_after_inside * second_inside
        + (1 - buy) * buy_after_outside * second_outside
    )
    def logsum(price, previous_choice):
        inside = BETA + ALPHA * price + gamma * (previous_choice == 1)
        outside = gamma * (previous_choice == 0)
        return np.logaddexp(outside, inside)

    surplus = (
        logsum(first_price, history)
        + buy * logsum(second_inside, 0)
        + (1 - buy) * logsum(second_outside, 1)
    ) / (-ALPHA)
    return np.array([surplus, profit, surplus + profit])


def percentage_change(new, baseline):
    return np.divide(
        100 * (new - baseline), abs(baseline),
        out=np.full_like(new, np.nan), where=baseline != 0,
    )


def save(figure, output, name):
    figure.savefig(output / name)
    plt.close(figure)


def write_welfare_tables(output, informed, baseline):
    header = [
        r'\begin{table}[htbp]',
        r'\centering\small',
    ]
    note = (
        r'\textit{Note.} Percentage changes are relative to fixed-belief common pricing '
        r'over two periods and use the absolute value of that baseline as the denominator. '
    )
    for by_quintile in (False, True):
        if by_quintile:
            title = 'Theoretical Welfare Changes by Switching-Preference Quintile'
            label = 'theory-welfare-quintiles'
            row_header = 'Quintile'
            table_note = note + r'Each quintile represents one of the five illustrative switching types.'
        else:
            title = 'Theoretical Welfare Changes under Type-Targeted Pricing'
            label = 'theory-welfare-summary'
            row_header = 'Initial history'
            table_note = note + r'Aggregates give equal weight to the five types. The pooled comparison gives equal weight to both initial histories.'
        lines = [
            *header, rf'\caption{{{title}}}', rf'\label{{tab:{label}}}',
            r'\begin{tabular}{lrrr}', r'\toprule',
            row_header + r' & Consumer surplus (\%) & Profit (\%) & Total welfare (\%) \\',
            r'\midrule',
        ]
        rows = []
        for history, name in enumerate(HISTORY_NAMES):
            if by_quintile:
                rows.append((rf'\multicolumn{{4}}{{l}}{{\textit{{Initially {name.lower()}}}}} \\', None, None))
                rows.extend(
                    (f'Q{index}', new, old)
                    for index, (new, old) in enumerate(zip(informed[history], baseline[history]), 1)
                )
                if history == 0:
                    rows.append((r'\addlinespace', None, None))
            else:
                rows.append((f'Initially {name.lower()}', informed[history].mean(0), baseline[history].mean(0)))
        if not by_quintile:
            rows.append(('Both histories', informed.mean((0, 1)), baseline.mean((0, 1))))
        for label_text, new, old in rows:
            if new is None:
                lines.append(label_text)
                continue
            cells = [label_text]
            for percent in percentage_change(new, old):
                cells.append(f'{percent:+,.2f}' if np.isfinite(percent) else 'Undefined')
            lines.append(' & '.join(cells) + r' \\')
        lines.extend([
            r'\bottomrule', r'\end{tabular}', r'\par\smallskip', r'{\footnotesize\raggedright',
            table_note, r'\par}', r'\end{table}',
        ])
        (output / f'{label}.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def plot_information_prices(output, common, known, filename):
    figure, axes = plt.subplots(2, 2, figsize=(8.4, 6), layout='constrained', sharex=True, sharey=True)
    labels = ('Period 1, initially inside', 'Period 1, initially outside',
              'Period 2, after inside', 'Period 2, after outside')
    for index, axis in enumerate(axes.flat):
        axis.axhline(common[index], label='Common price', linestyle='--', color='0.35')
        axis.plot(TYPES, known[:, index], 'o-', label='Type known')
        axis.set(title=labels[index], xticks=TYPES)
    axes[0, 0].legend(frameon=False)
    figure.supxlabel(r'Switching utility $\gamma$')
    figure.supylabel('Optimal price ($)')
    save(figure, output, filename)


def write_distribution_sensitivity(output, common, known, informed):
    scenarios = [('Equal weights', common)]
    for index, gamma in enumerate(TYPES):
        weights = np.full(len(TYPES), 0.10)
        weights[index] = 0.60
        np.testing.assert_allclose(weights.sum(), 1.)
        scenarios.append((rf'$\gamma={gamma:g}$', solve_policy(TYPES, weights)))

    price_rows = []
    figures = []
    for index, (label, policy) in enumerate(scenarios):
        price_rows.append(' & '.join([label, *(f'{price:.3f}' for price in policy)]) + r' \\')
        if index == 0:
            continue
        gamma = TYPES[index - 1]
        filename = f'theory-prices-majority-{gamma:g}.pdf'
        plot_information_prices(output, policy, known, filename)
        baseline = evaluate_by_type([policy] * len(TYPES))
        plot_information_welfare(
            output, percentage_change(informed, baseline),
            f'theory-welfare-majority-{gamma:g}.pdf', by_quintile=False,
        )
        if index == 1:
            continue
        figures.extend([
            r'\begin{figure}[p]',
            r'\centering',
            rf'\includegraphics[width=\linewidth]{{assets/theory_distribution_sensitivity/{filename}}}',
            rf'\caption{{Optimal common and type-known prices when {label} has a 60\% share.}}',
            r'\end{figure}',
        ])

    lines = [
        r'\section{Sensitivity to the Distribution of Switching Types}',
        r'\label{app:theory-type-distributions}',
        r'Each alternative assigns 60\% of consumers to the indicated switching type and 10\% to each other type. '
        r'Both pricing regimes use the same type shares for every history. '
        r'Type-known prices depend on the consumer\textquotesingle s switching type and purchase history, so they are the same across distributions.',
        r'\begin{table}[htbp]',
        r'\centering\small',
        r'\caption{Optimal common prices by type distribution (dollars)}',
        r'\label{tab:theory-distribution-prices}',
        r'\begin{tabular}{lrrrr}',
        r'\toprule',
        r' & \multicolumn{2}{c}{Period 1, initially} & \multicolumn{2}{c}{Period 2, after} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
        r'Type with 60\% share & Inside & Outside & Inside & Outside \\',
        r'\midrule',
        *price_rows,
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table}',
        r'\FloatBarrier',
        *figures,
        r'\FloatBarrier',
    ]
    (output / 'theory_distribution_sensitivity.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build(output):
    output.mkdir(parents=True, exist_ok=False)
    gamma = np.linspace(-3, 3, 601)
    prices = np.array([known_type_prices(value) for value in gamma])
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), layout='constrained', sharey=True)
    for period, axis in enumerate(axes):
        for history, name in enumerate(HISTORY_NAMES):
            axis.plot(gamma, prices[:, 2 * period + history], label=name)
        axis.set(title=f'Period {period + 1}', xticks=[0])
        axis.legend(frameon=False)
    axes[0].set_ylabel('Optimal price ($)')
    save(figure, output, 'known-type-prices.pdf')

    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), layout='constrained', sharey=True)
    for initial, axis in enumerate(axes):
        for first_choice, name in enumerate(HISTORY_NAMES):
            ratio = prices[:, initial] / prices[:, 2 + first_choice]
            axis.plot(gamma, ratio, label=f'First choice: {name.lower()}')
        axis.set(title=f'Initially {HISTORY_NAMES[initial].lower()}', xticks=[0])
        axis.legend(frameon=False)
    axes[0].set_ylabel('First price / second price')
    save(figure, output, 'known-type-price-ratios.pdf')

    second_profit = np.column_stack([
        prices[:, 2 + history] * purchase_probability(prices[:, 2 + history], history, gamma)
        for history in HISTORIES
    ])
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), layout='constrained', sharey=True)
    for initial, axis in enumerate(axes):
        for first_choice, name in enumerate(HISTORY_NAMES):
            path_profit = second_profit[:, first_choice].copy()
            if first_choice == 0:
                path_profit += prices[:, initial]
            change = percentage_change(path_profit, path_profit[len(gamma) // 2])
            axis.plot(gamma, change, label=f'First choice: {name.lower()}')
        axis.set(title=f'Initially {HISTORY_NAMES[initial].lower()}', xticks=[0])
        axis.legend(frameon=False)
    axes[0].set_ylabel(r'Profit change vs. same path at $\gamma=0$ (%)')
    save(figure, output, 'known-type-path-profit.pdf')

    known = np.array([known_type_prices(value) for value in TYPES])
    for value, policy in zip(TYPES, known):
        np.testing.assert_allclose(solve_policy(np.array([value]), np.ones(1)), policy, atol=3e-7)
    common = solve_policy(TYPES, np.full(len(TYPES), 1 / len(TYPES)))
    plot_information_prices(output, common, known, 'information-prices.pdf')

    baseline = evaluate_by_type([common] * len(TYPES))
    informed = evaluate_by_type(known)
    write_welfare_tables(output, informed, baseline)
    write_distribution_sensitivity(output, common, known, informed)
    plot_information_welfare(output, percentage_change(informed, baseline), 'information-welfare.pdf')


def evaluate_by_type(policies):
    return np.array([
        [evaluate(policy, gamma, history) for policy, gamma in zip(policies, TYPES)]
        for history in HISTORIES
    ])


def plot_information_welfare(output, changes, filename, *, by_quintile=True):
    labels = [f'Q{i}' if by_quintile else f'{gamma:g}' for i, gamma in enumerate(TYPES, 1)]
    with plt.rc_context({'axes.unicode_minus': False}):
        figure, axes = plt.subplots(
            2, 3, figsize=(10, 5.2), sharex=True, sharey='row', layout='constrained',
        )
        for initial, row in enumerate(axes):
            state = HISTORY_NAMES[initial].lower()
            for column, (axis, measure) in enumerate(zip(
                row, ('Consumer surplus', 'Profit', 'Total welfare'),
            )):
                axis.bar(labels, changes[initial, :, column], color='#31586f')
                axis.axhline(0, color='0.4', linewidth=0.8)
                axis.set_title(f'{measure}\\nInitially {state}', fontsize=10)
            row[0].yaxis.set_major_locator(MaxNLocator(nbins=7))
            lower, upper = row[0].get_ylim()
            ticks = row[0].get_yticks()
            if not any(lower <= tick < 0 for tick in ticks):
                negative_ticks = [tick for tick in ticks if tick < 0]
                if negative_ticks:
                    row[0].set_ylim(max(negative_ticks), upper)
        figure.supxlabel('Switching-preference quintile' if by_quintile else r'Switching utility $\gamma$')
        figure.supylabel('Change relative to common pricing (%)')
    save(figure, output, filename)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    build(parser.parse_args().output)
