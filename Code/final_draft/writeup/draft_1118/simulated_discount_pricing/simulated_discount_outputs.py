"""Write tables and publication figures from the solved pricing exercise."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from empirical_simulated_discount_pricing import DECISIONS, welfare_summary

QUINTILES = [f'Q{i}' for i in range(1, 6)]
TITLES = ('Period 1, initially inside', 'Period 1, initially outside',
          'Period 2, following inside', 'Period 2, following outside')


def save(fig, output, name):
    fig.savefig(output / f'{name}.pdf', bbox_inches='tight',
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def price_summary(prices, weights, label):
    weights = np.asarray(weights, dtype=int)
    prices = np.asarray(prices, dtype=float)
    order = np.argsort(prices, kind='stable')
    prices, weights = prices[order], weights[order]
    cumulative = weights.cumsum()
    mean = np.average(prices, weights=weights)
    probabilities = np.array([.05, .10, .25, .50, .75, .90, .95])
    # Linear interpolation over the sample expanded by its integer weights.
    ranks = (cumulative[-1] - 1) * probabilities
    left = prices[np.searchsorted(cumulative, np.floor(ranks), side='right')]
    right = prices[np.searchsorted(cumulative, np.ceil(ranks), side='right')]
    percentiles = left + (ranks - np.floor(ranks))*(right-left)
    return dict(distribution=label, observations=int(cumulative[-1]), mean=mean,
                standard_deviation=np.sqrt(np.average((prices-mean)**2, weights=weights)),
                minimum=prices[0], maximum=prices[-1],
                **dict(zip(('p05', 'p10', 'p25', 'median', 'p75', 'p90', 'p95'), percentiles)))


def plot_baseline(menus, selected, output, *, focal_flavor="plain"):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout='constrained')
    prices = menus[f"price_{focal_flavor}"]
    extent = (prices.min(), prices.max())
    low, high = extent
    if low == high:
        low, high = max(0, low-.05), high+.05
    bins = np.linspace(low, high, 39)
    axes[0].hist(prices, bins=bins, weights=np.full(len(menus), 100/len(menus)),
                 color='#31586f')
    axes[0].set(title='Direct store-week menus', ylabel='Share of observations (%)')
    for period in (1, 2):
        axes[1].hist(selected[f'baseline_period{period}'], bins=bins, weights=100*selected.weight,
                     histtype='step', linewidth=1.7, label=f'Period {period}')
    axes[1].set(title='Baseline environments used', ylabel='Environment weight (%)')
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.set(xlabel=f'{focal_flavor.capitalize()}-yogurt baseline price ($)')
    save(fig, output, 'observed_baseline_price_distribution')


def plot_policy(policy, output, column, ylabel, stem, *, relative_to_common=False):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.6), sharex=True, sharey=True, layout='constrained')
    for axis, decision, title in zip(axes.flat, DECISIONS, TITLES):
        data = policy[policy.decision == decision]
        common = data[data.regime == 'common']
        groups = data[data.regime == 'targeted']
        common_value = np.average(common[column], weights=common.environment_weight)
        values = []
        for quintile in QUINTILES:
            group = groups[groups.quintile == quintile]
            values.append(np.average(group[column], weights=group.environment_weight))
        if relative_to_common:
            values = (100 * (np.asarray(values) - common_value) / abs(common_value)
                      if common_value != 0 else np.full(len(values), np.nan))
            if common_value == 0:
                title += '\nRelative change undefined'
            common_value = 0
        baseline_label = 'Uniform discount' if relative_to_common else 'Common-discount pricing'
        axis.axhline(common_value, linestyle='--', color='0.4', label=baseline_label)
        axis.plot(QUINTILES, values, 'o-', color='#31586f', label='Quintile-targeted discount pricing')
        axis.set_title(title)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel('Switching-preference quintile')
    fig.supylabel(ylabel)
    save(fig, output, stem)


def plot_welfare(summary, output, difference, ylabel, stem):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True, sharey='row', layout='constrained')
    for row, (history, state) in zip(axes, [('j', 'Initially inside'), ('0', 'Initially outside')]):
        points = summary[summary.history == history].set_index('quintile').reindex(QUINTILES)
        for axis, (metric, name) in zip(row, [('consumer_surplus', 'Consumer surplus'),
                                              ('profit', 'Profit'), ('total_welfare', 'Total welfare')]):
            axis.bar(QUINTILES, points[difference + '_change_' + metric], color='#31586f')
            axis.axhline(0, color='0.4', lw=.8)
            axis.set_title(f'{name}\n{state}', fontsize=10)
        if difference == 'pct':
            show_negative_welfare_tick(row[0])
    fig.supxlabel('Switching-preference quintile')
    fig.supylabel(ylabel)
    save(fig, output, stem)


def show_negative_welfare_tick(axis):
    lower, upper = axis.get_ylim()
    ticks = axis.get_yticks()
    visible = ticks[(ticks >= lower) & (ticks <= upper)]
    if np.any(visible < 0) or len(ticks) < 2:
        return
    step = ticks[1] - ticks[0]
    negative_tick = -step
    axis.set_yticks(np.r_[negative_tick, visible])
    axis.set_ylim(min(lower, negative_tick - 0.1 * step), upper)


def aggregate_policy(policy):
    """Average policy outputs across environments before exporting."""
    groups = ['regime', 'quintile', 'decision']
    columns = ['price', 'discount_percent']
    rows = []
    for key, decisions in policy.groupby(groups, sort=False):
        averages = np.average(decisions[columns], axis=0, weights=decisions.environment_weight)
        rows.append(dict(zip(groups + columns, (*key, *averages))))
    return pd.DataFrame(rows, columns=groups + columns)


def write_results(output, menus, counts, exact, environments, method, policy, welfare,
                  diagnostics, demand, controlled, args, *, percentage_plots_only=False,
                  focal_flavor="plain", report_offered_prices=True):
    server_only = output / 'server_only'
    server_only.mkdir(mode=0o700, exist_ok=True)
    baseline_output = output if focal_flavor == 'plain' else server_only
    distributions = [price_summary(menus[f'price_{focal_flavor}'], np.ones(len(menus), dtype=int),
                                   'direct_store_week_menus')]
    for label, pairs, weights in [('all_matched_pairs', exact, 'source_pairs'),
                                  ('used_environments', environments, 'represented_pairs')]:
        for period in (1, 2):
            distributions.append(price_summary(pairs[f'baseline_period{period}'], pairs[weights],
                                               f'{label}_period{period}'))
    pd.DataFrame(distributions).to_csv(baseline_output / 'baseline_price_summary.csv', index=False)
    env_welfare = welfare_summary(welfare, ['environment_id', 'history'])
    profit = env_welfare.pivot(index='environment_id', columns='history', values='dollar_change_profit')
    profit = profit.rename(columns={'j': 'targeted_minus_common_profit_initially_inside',
                                    '0': 'targeted_minus_common_profit_initially_outside'})
    environment_report = environments.assign(pairing_method=method, **counts,
        exact_unique_pairs=len(exact), source_pair_count=int(exact.source_pairs.sum()))
    environment_report = environment_report.merge(profit, on='environment_id', validate='one_to_one')
    environment_report.to_csv(server_only / 'price_environment_diagnostics.csv', index=False)
    policy.drop(columns='price').to_csv(server_only / 'optimal_discounts_by_environment.csv', index=False)
    if report_offered_prices:
        policy.drop(columns='discount_percent').rename(columns={'price': 'offered_price'}).to_csv(
            server_only / 'optimal_offered_prices_by_environment.csv', index=False)
    diagnostics.to_csv(server_only / 'optimization_diagnostics.csv', index=False)

    summary = aggregate_policy(policy)
    summary.drop(columns='price').to_csv(output / 'optimal_discounts_by_quintile.csv', index=False)
    if report_offered_prices:
        summary.drop(columns='discount_percent').rename(columns={'price': 'offered_price'}).to_csv(
            output / 'optimal_offered_prices.csv', index=False)
    by_group = welfare_summary(welfare, ['history', 'quintile'])
    by_history = welfare_summary(welfare, ['history'])
    aggregate = welfare_summary(welfare, [])
    for name, table in [('welfare_by_quintile', by_group), ('welfare_by_initial_state', by_history),
                        ('aggregate_welfare', aggregate)]:
        if name != 'welfare_by_quintile':
            table['targeted_profit_at_least_common'] = table['dollar_change_profit'] >= -1e-9
        table.to_csv(output / f'{name}.csv', index=False, na_rep='undefined')

    plot_baseline(menus, environments, baseline_output, focal_flavor=focal_flavor)
    plot_policy(policy, output, 'discount_percent', 'Discount from observed baseline (%)', 'optimal_discounts')
    plot_policy(policy, output, 'discount_percent', 'Change relative to uniform discount (%)',
                'discount_difference_from_uniform', relative_to_common=True)
    if report_offered_prices:
        plot_policy(policy, output, 'price', 'Offered price ($)', 'optimal_offered_prices')
    plot_welfare(by_group, output, 'pct', 'Change in utility units vs. common pricing (%)',
                 'welfare_percentage_changes')
    if not percentage_plots_only:
        plot_welfare(by_group, output, 'dollar', 'Targeted minus common-discount pricing ($ per consumer)',
                     'welfare_dollar_changes')

    identifying_paths = {'fit_dir', 'weekly_input', 'estimates', 'output'}
    notes = dict(focal_flavor=focal_flavor, calibration=vars(demand), estimates_include_price_control=controlled,
                 calibration_description='Stylized binary calibration using estimated switching-preference heterogeneity.',
                 novelty_mapping=(
                     'Estimated continuous flavor novelty is on [0,1]. '
                     f'For the inside option, q is {demand.q_after_yogurt:g} after {focal_flavor} and +1 after outside. '
                     f'For the outside option, q is {int(demand.switching_to_outside)} after {focal_flavor} and 0 after outside.'
                 ),
                 utility=(
                     f'Inside utility is the {focal_flavor} intercept plus mean alpha times price plus gamma times inside q. '
                     'Outside utility is gamma times outside q. Consumer surplus uses the logsum of both utilities.'
                 ),
                 initial_state_weights={'inside': .5, 'outside': .5}, marginal_cost=0,
                 periods_equally_weighted=True, posterior_learning=False, pairing_method=method,
                 provenance=f'Store-week {focal_flavor} price menus from the retained estimation panel in unchanged price units.',
                 settings={k: v for k, v in vars(args).items() if k not in identifying_paths})
    (output / 'run_notes.json').write_text(json.dumps(notes, indent=2) + '\n')
    print(aggregate[['dollar_change_consumer_surplus', 'dollar_change_profit',
                     'dollar_change_total_welfare', 'targeted_profit_at_least_common']]
          .to_string(index=False), flush=True)
    if (by_history.dollar_change_profit < -1e-9).any():
        print('Targeting lowers ex ante profit in at least one initial history under the '
              'fixed-belief terminal decision rule. See server_only/price_environment_diagnostics.csv.', flush=True)
