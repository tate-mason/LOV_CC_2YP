"""Apply the fitted weekly category model to plain-only discounts on Sapelo."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[3]
sys.path[:0] = [str(CODE / path) for path in
                ('privacy', 'final_simple', 'final_simple/server', 'final_simple/demand')]
sys.path.insert(0, str(HERE.parent / 'appendix'))
from server_data_policy import require_data_path, require_server

FLAVORS = ('other', 'berry', 'plain')
HISTORIES = ('no yogurt', 'yogurt')
METRICS = ('consumer_surplus', 'revenue', 'total_welfare')


def simulate(discount, menu, gamma, initial_yogurt, alpha, beta):
    """One modeled shopping week. Rival prices stay at their observed quotes."""
    offered_plain = menu[2] * (1 - np.asarray(discount))
    intercept = beta + alpha * menu
    shift = -gamma if initial_yogurt else gamma
    rival_logsum = np.logaddexp(intercept[0], intercept[1]) + shift
    plain_value = beta[2] + alpha * offered_plain[..., None] + shift
    inside_logsum = np.logaddexp(rival_logsum, plain_value)
    logsum = np.logaddexp(0, inside_logsum)
    yogurt = np.exp(inside_logsum - logsum)
    revenue = offered_plain[..., None] * np.exp(plain_value - logsum)
    # Match the category run's switching-utility normalization for welfare.
    surplus = (logsum + (gamma if initial_yogurt else 0)) / -alpha
    return yogurt, revenue, surplus


def paths(discount, menus, gamma, initial_yogurt, alpha, beta, terminal):
    yogurt, revenue, surplus = simulate(discount, menus[0], gamma, initial_yogurt, alpha, beta)
    _, rev0, cs0 = terminal[0]
    _, rev1, cs1 = terminal[1]
    revenue = revenue + yogurt * rev1 + (1 - yogurt) * rev0
    surplus = surplus + yogurt * cs1 + (1 - yogurt) * cs0
    return dict(consumer_surplus=surplus, revenue=revenue, total_welfare=surplus + revenue)


def solve(menus, gamma, weights, alpha, beta, initial_yogurt, cap, grid_points):
    from empirical_simulated_discount_pricing import optimize_price

    def best(menu, objective):
        price, discount, _ = optimize_price(
            menu[2], cap, alpha, 1e-8, grid_points,
            lambda prices: objective(1 - prices / menu[2]) @ weights)
        assert np.isclose(price, menu[2] * (1 - discount)) and price >= 0
        return discount

    # Each terminal decision uses the same prior type weights as period one.
    last = [best(menus[1], lambda d: simulate(d, menus[1], gamma, state, alpha, beta)[1])
            for state in (0, 1)]
    terminal = [simulate(d, menus[1], gamma, state, alpha, beta)
                for state, d in enumerate(last)]
    first = best(menus[0], lambda d: paths(
        d, menus, gamma, initial_yogurt, alpha, beta, terminal)['revenue'])
    return (first, *last)


def evaluate(policy, menus, gamma, history, alpha, beta):
    first, after_no, after_yes = policy
    terminal = [simulate(d, menus[1], gamma, state, alpha, beta)
                for state, d in enumerate((after_no, after_yes))]
    return paths(first, menus, gamma, history, alpha, beta, terminal)


def report(environments, params, cap, grid, nodes, output, *, retained_quantiles=(.05, .95)):
    alpha = -np.exp(params.mu_log_minus_alpha + .5 * params.sd_log_minus_alpha**2)
    beta = params.inside_constant + np.array([0., params.beta_berry, params.beta_plain])
    x, w = np.polynomial.legendre.leggauss(nodes)
    lower, upper = retained_quantiles
    quantiles = lower + (upper-lower) * (np.arange(5)[:, None] + (x+1)/2) / 5
    gamma = params.mean_novelty + params.sd_novelty * ndtri(quantiles)
    weights = w / 2
    outcomes = np.zeros((2, 5, 2, len(METRICS)))
    prices = np.zeros((2, 5, 2, 3))
    discounts = np.zeros_like(prices)
    counts = np.zeros(2, dtype=int)
    menu_cols = [f'price_{f}_p{period}' for period in (1, 2) for f in FLAVORS]
    for index, row in enumerate(environments.itertuples(index=False), start=1):
        menus = np.array([getattr(row, field) for field in menu_cols]).reshape(2, 3)
        history, n = int(row.initial_yogurt), int(row.households)
        counts[history] += n
        uniform = solve(menus, gamma.ravel(), np.tile(weights/5, 5), alpha, beta, history, cap, grid)
        for q, group in enumerate(gamma):
            informed = solve(menus, group, weights, alpha, beta, history, cap, grid)
            for r, policy in enumerate((uniform, informed)):
                values = evaluate(policy, menus, group, history, alpha, beta)
                outcomes[history, q, r] += n * np.array([float(values[m] @ weights) for m in METRICS])
                prices[history, q, r] += n * menus[[0, 1, 1], 2] * (1 - np.array(policy))
                discounts[history, q, r] += n * 100 * np.array(policy)
        if index % 1000 == 0:
            print(f'Solved {index:,} of {len(environments):,} menu/history combinations.', flush=True)
    if (counts == 0).any():
        raise ValueError('Both initial histories must have complete menus for both pricing weeks.')
    price_rows, effect_rows, quintile_rows = [], [], []

    def effect(label, q, data):
        uniform, informed = data
        pct = np.divide(100*(informed-uniform), np.abs(uniform),
                        out=np.full(len(METRICS), np.nan), where=np.abs(uniform) > 1e-12)
        return {'initial_history': label, 'quintile': q,
                **{f'{m}_{regime}': value for regime, values in
                   [('uniform', uniform), ('informed', informed)]
                   for m, value in zip(METRICS, values)},
                **{m+'_pct': value for m, value in zip(METRICS, pct)}}

    for h, label in enumerate(HISTORIES):
        means = outcomes[h] / counts[h]
        effect_rows.append(effect(label, 'All', means.mean(axis=0)))
        for q in range(5):
            quintile_rows.append(effect(label, q+1, means[q]))
            for r, regime in enumerate(('Uniform', 'Informed')):
                price_rows.append(dict(initial_history=label, quintile=q+1, regime=regime,
                                       **dict(zip(('period1', 'period2_after_no_yogurt', 'period2_after_yogurt'),
                                                  prices[h, q, r] / counts[h]))))
    effect_rows.append(effect('Pooled (observed weights)', 'All', outcomes.sum(axis=0).mean(axis=0)/counts.sum()))
    equal_history = (outcomes / counts[:, None, None, None]).mean(axis=(0, 1))
    effect_rows.append(effect('Pooled (equal history weights)', 'All', equal_history))
    pd.DataFrame(effect_rows).to_csv(output/'changes_by_initial_history.csv', index=False, na_rep='undefined')
    pd.DataFrame(quintile_rows).to_csv(output/'changes_by_quintile.csv', index=False, na_rep='undefined')
    pd.DataFrame(price_rows).to_csv(output/'plain_offered_prices.csv', index=False)
    format_old_results(output, effect_rows, quintile_rows, prices, discounts, counts)
    return dict(alpha=float(alpha), flavor_beta=dict(zip(FLAVORS, beta.tolist())),
                initial_history_counts=dict(zip(HISTORIES, counts.tolist())))


def format_old_results(output, effects, quintiles, prices, discounts, counts):
    from build_corrected_draft_exhibits import plot_welfare_by_initial_history
    from empirical_simulated_discount_pricing import DECISIONS
    from simulated_discount_outputs import plot_policy, plot_welfare

    policy = []
    # Each first-period panel averages menus for its initial state. Each
    # continuation panel averages the second-week menus in the retained cohort.
    for q in range(5):
        for r, regime in enumerate(('common', 'targeted')):
            for decision, history, period in zip(DECISIONS, (1, 0, None, None), (0, 0, 2, 1)):
                def average(values):
                    if history is None:
                        return values[:, q, r, period].sum() / counts.sum()
                    return values[history, q, r, period] / counts[history]
                policy.append(dict(decision=decision, regime=regime, quintile=f'Q{q+1}',
                                   environment_weight=1., price=average(prices),
                                   discount_percent=average(discounts)))
    policy = pd.DataFrame(policy)
    plot_policy(policy, output, 'price', 'Offered price ($)', 'optimal_offered_prices')
    plot_policy(policy, output, 'discount_percent', 'Discount from observed baseline (%)', 'optimal_discounts')

    by_quintile = pd.DataFrame(quintiles)
    by_quintile['history'] = by_quintile.initial_history.map({'yogurt': 'j', 'no yogurt': '0'})
    by_quintile['quintile'] = 'Q' + by_quintile.quintile.astype(str)
    for metric in METRICS:
        name = 'profit' if metric == 'revenue' else metric
        by_quintile['percent_change_'+name] = by_quintile[metric+'_pct']
    plot_welfare(by_quintile, output, 'percent',
                 'Change relative to common-discount pricing (%)', 'welfare_percentage_changes')
    by_history = pd.DataFrame(
        [{('pct_change_profit' if metric == 'revenue' else f'pct_change_{metric}'):
          effects[index][metric+'_pct'] for metric in METRICS} for index in (1, 0, 3)],
        index=['j', '0', 'both'])
    plot_welfare_by_initial_history(by_history, output)

    lines = [
        r'\begin{table}[htbp]', r'\centering\small',
        r'\caption{Welfare Changes under Quintile-Targeted Discount Pricing}',
        r'\label{tab:observed-discount-summary}', r'\begin{tabular}{lrrrrrr}', r'\toprule',
        r' & \multicolumn{2}{c}{Consumer surplus} & \multicolumn{2}{c}{Profit} & \multicolumn{2}{c}{Total welfare} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
        r'Initial history & Dollars & Percent & Dollars & Percent & Dollars & Percent \\', r'\midrule',
    ]
    for index, label in [(1, 'Initially inside'), (0, 'Initially outside'), (3, 'Both histories')]:
        row = effects[index]
        cells = []
        for metric in METRICS:
            cells.append(f'{row[metric+"_informed"]-row[metric+"_uniform"]:+.5f}')
            percent = row[metric+'_pct']
            cells.append(f'{percent:+.2f}' if np.isfinite(percent) else 'Undefined')
        lines.append(' & '.join([label, *cells]) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\par\smallskip\footnotesize',
                  r'\textit{Note:} Dollar changes are per modeled consumer over two periods. Percentage changes are relative to the corresponding common-discount outcome. The pooled comparison gives equal weight to the two initial histories. Profit equals revenue at zero marginal cost.',
                  r'\end{table}'])
    (output/'discount-summary.tex').write_text('\n'.join(lines) + '\n')


def demand_assets(output, estimates, *, no_trim=False):
    from build_observed_discount_results import plot_gamma, write_table, write_wtp

    p = estimates['estimate']
    alpha_mean = -np.exp(p.mu_log_minus_alpha + .5 * p.sd_log_minus_alpha**2)
    alpha_sd = -alpha_mean * np.sqrt(np.expm1(p.sd_log_minus_alpha**2))
    rows = [
        ('Inside constant (other yogurt)', p.inside_constant),
        ('Berry increment', p.beta_berry),
        ('Plain increment', p.beta_plain),
        (r'Mean price sensitivity ($E[\alpha_i]$)', alpha_mean),
        (r'Mean of switching utility $\gamma_i$', p.mean_novelty),
        (r'SD of switching utility $\gamma_i$', p.sd_novelty),
        (r'SD of price sensitivity ($\operatorname{SD}(\alpha_i)$)', alpha_sd),
    ]
    write_table(output, 'demand-estimates',
                [f'{label} & {value:.4f} & -- ' + r'\\' for label, value in rows],
                'The outcome is weekly yogurt purchase. The category refit exports point estimates.',
                title='Random-Coefficient Category Demand Estimates')
    write_wtp(output, estimates, title='Implied Willingness to Pay from Category Demand Estimates')
    plot_gamma(p.mean_novelty, p.sd_novelty, output, title='Category demand fit',
               retain_full_distribution=no_trim)


def baseline_assets(output, environments, direct_prices):
    from simulated_discount_outputs import plot_baseline, price_summary

    pairs = environments.rename(columns={'price_plain_p1': 'baseline_period1',
                                         'price_plain_p2': 'baseline_period2'})
    counts = pairs.households.to_numpy()
    pairs = pairs.assign(weight=counts / counts.sum())
    plot_baseline(pd.DataFrame({'price_plain': direct_prices}), pairs, output)
    lines = [
        r'\begin{table}[htbp]', r'\centering\small',
        r'\caption{Observed Plain-Yogurt Baseline Prices}',
        r'\label{tab:simulated-baseline-prices}', r'\begin{tabular}{lrrrrrr}', r'\toprule',
        r'Price sample & Observations & Mean & SD & 5th pct. & Median & 95th pct. \\', r'\midrule',
    ]
    samples = [('Direct store-week menus', direct_prices, np.ones(len(direct_prices), dtype=int))]
    for group in ('All pairs', 'Used pairs'):
        for period, name in enumerate(('one', 'two'), start=1):
            samples.append((f'{group}, period {name}', pairs[f'baseline_period{period}'], counts))
    for label, prices, weights in samples:
        row = price_summary(prices, weights, label)
        values = [label, f'{row["observations"]:,}']
        values.extend(f'{row[key]:.2f}' for key in ('mean', 'standard_deviation', 'p05', 'median', 'p95'))
        lines.append(' & '.join(values) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\par\smallskip\footnotesize',
                  r'\textit{Note:} Prices are dollars per package. All complete observed menu pairs are used, weighted by their frequencies.',
                  r'\end{table}'])
    (output/'baseline-summary.tex').write_text('\n'.join(lines) + '\n')


def main():
    require_server()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--category-results', type=Path, required=True,
                        help='RESULTS_ONLY directory from the converged category-switching refit')
    parser.add_argument('--fit-dir', type=Path, required=True,
                        help='Prior novelty-only fit used to launch the category refit; sample provenance only')
    parser.add_argument('--sample', type=Path)
    parser.add_argument('--flavors', type=Path)
    parser.add_argument('--panel', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-discount', type=float, default=1.)
    parser.add_argument('--grid-points', type=int, default=101)
    parser.add_argument('--points-per-quintile', type=int, default=21)
    parser.add_argument('--no-trim', action='store_true',
                        help='Price over the entire fitted switching distribution.')
    args = parser.parse_args()
    if not 0 <= args.max_discount <= 1 or args.grid_points < 3 or args.points_per_quintile < 1:
        parser.error('Require a discount cap in [0, 1], at least three grid points, and positive quadrature size.')
    if (args.sample is None) != (args.flavors is None):
        parser.error('Supply rebuilt sample and flavors together.')
    for path in (args.category_results, args.fit_dir, args.sample, args.flavors, args.panel, args.output):
        if path is not None:
            require_data_path(path)
    if args.output.exists():
        raise FileExistsError(args.output)

    from run_category_switching import prepare
    fit = json.loads((args.category_results/'fit_summary.json').read_text())
    previous_hash = hashlib.sha256((args.fit_dir/'point_estimates.csv').read_bytes()).hexdigest()
    if (fit['model'] != 'category_switching_with_flavor_tastes' or not fit['converged']
            or fit['habit'] or tuple(fit['flavors']) != FLAVORS
            or fit['input_parameter_sha256'] != previous_hash
            or fit['refit_on_rebuilt_sample'] != (args.sample is not None)):
        raise ValueError('The supplied estimates and sample provenance do not match the converged category refit.')
    settings = json.loads((args.fit_dir/'fit.json').read_text())['settings']
    for key in ('sample', 'flavors', 'panel'):
        settings[key] = getattr(args, key) or Path(settings[key])
        require_data_path(settings[key])
    mapping_hash = hashlib.sha256(settings['flavors'].read_bytes()).hexdigest()
    if mapping_hash != fit.get('flavor_mapping_sha256'):
        raise ValueError('The flavor mapping differs from the one used for the category refit.')
    settings['household_dma_column'] = 'dma_cd'
    saved_audit = json.loads((args.category_results/'sample_audit.json').read_text())
    estimates = pd.read_csv(args.category_results/'point_estimates.csv')
    if estimates.at_bound.any() or not np.isfinite(estimates.estimate).all():
        raise ValueError('Category estimates contain invalid or boundary parameters.')
    estimates = estimates.set_index('parameter', verify_integrity=True)
    params = estimates.estimate
    if params.sd_log_minus_alpha < 0 or params.sd_novelty <= 0:
        raise ValueError('Invalid fitted standard deviation.')
    environments, audit, direct_prices = prepare(
        SimpleNamespace(**settings), list(FLAVORS), pricing_menus=True)
    if audit != saved_audit:
        raise ValueError('Reconstructed sample audit differs from the fitted sample.')
    args.output.mkdir(parents=True)
    retained_quantiles = (0., 1.) if args.no_trim else (.05, .95)
    demand_assets(args.output, estimates, no_trim=args.no_trim)
    print(f'Solving {len(environments):,} distinct menu/history combinations.', flush=True)
    notes = report(environments, params, args.max_discount, args.grid_points,
                   args.points_per_quintile, args.output, retained_quantiles=retained_quantiles)
    baseline_assets(args.output, environments, direct_prices)
    notes.update(initialization='first actual observed shopping week', pricing_weeks='second and third actual observed shopping weeks',
                 history_transition='any yogurt switches to yogurt history; no yogurt switches to outside history',
                 focal_flavor='plain', fixed_prices=['other', 'berry'], information_updates=False,
                 objective='plain revenue at zero marginal cost', max_discount=args.max_discount,
                 gamma_retained_quantiles=retained_quantiles, published_pooled_history_weights='equal',
                 fitted_history_counts={'no yogurt':audit['initial_outside'], 'yogurt':audit['initial_inside']},
                 flavor_mapping_sha256=mapping_hash,
                 category_estimate_sha256=hashlib.sha256((args.category_results/'point_estimates.csv').read_bytes()).hexdigest(),
                 grid_points=args.grid_points, points_per_quintile=args.points_per_quintile)
    (args.output/'pricing_audit.json').write_text(json.dumps(notes, indent=2)+'\n')


if __name__ == '__main__':
    main()
