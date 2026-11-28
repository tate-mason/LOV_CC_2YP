"""Observed-price discount robustness. The CLI performs server-only empirical I/O."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm

PROJECT = Path(__file__).resolve().parents[5]
for folder in ('Code/privacy', 'Code/final_simple/server', 'Code/final_simple/demand'):
    sys.path.insert(0, str(PROJECT / folder))
from server_data_policy import require_data_path, require_server
import empirical_observed_discount_pricing as pricing


@dataclass(frozen=True)
class Scenario:
    name: str = 'baseline'
    focal: str = 'plain'
    alpha: str = 'mean'
    dispersion: float = 1.0
    retained_mass: float = .90
    cap: float = 1.0


BASELINE = Scenario()
HISTORIES = ('j', '0')
METRICS = ('consumer_surplus', 'profit', 'total_welfare')
OFFER_NAMES = ('t1_outside', 't1_inside', 't2_after_outside', 't2_after_inside')


def scenario_suite():
    yield BASELINE
    yield replace(BASELINE, name='alpha_median', alpha='median')
    for dispersion in (.5, 1.5):
        yield replace(BASELINE, name=f'gamma_{dispersion:g}', dispersion=dispersion)
    for mass in (1., .8):
        yield replace(BASELINE, name=f'trim_{mass:g}', retained_mass=mass)
    for cap in (.2, .4):
        yield replace(BASELINE, name=f'cap_{cap:g}', cap=cap)
    for focal in ('berry', 'other'):
        yield replace(BASELINE, name=f'focal_{focal}', focal=focal)


def policy_parameters(estimates, scenario):
    parameters = dict(estimates)
    if scenario.alpha == 'median':
        parameters['alpha_mean'] = -np.exp(parameters['mu_log_minus_alpha'])
    elif scenario.alpha != 'mean':
        parameters['alpha_mean'] = float(scenario.alpha)
    alpha = parameters['alpha_mean']
    if not np.isfinite(alpha) or alpha >= 0:
        raise ValueError('Pricing alpha must be finite and negative.')
    parameters['sd_novelty'] *= scenario.dispersion
    premium = 0. if scenario.focal == 'other' else parameters['beta_' + scenario.focal]
    parameters['beta_binary'] = parameters['inside_constant'] + premium
    return parameters


def classify(windows, parameters, grid):
    nodes, bins, alpha_nodes = grid
    rows = []
    for window in windows:
        posterior = pricing.infer_gamma_posterior(window['training'], parameters, nodes, alpha_nodes)
        masses = np.bincount(bins, weights=posterior, minlength=6)[1:]
        evaluation = {key: window[key] for key in ('h0', 'p1', 'p2', 'cf1', 'cf2')}
        rows.append(dict(evaluation, q=int(masses.argmax() + 1), gamma_posterior=posterior))
    return rows


def fit_policy(sample, nodes, parameters, cap, *, restarts=True):
    discounts, converged, value = pricing.optimize_discounts(
        sample, nodes, parameters, restarts=restarts, cap=cap)
    zero_value = pricing.policy_objectives(sample, nodes, parameters, np.zeros(4))[0].mean()
    if not np.isfinite(value) or value < zero_value - 1e-8:
        raise RuntimeError('The optimized objective is below the no-discount benchmark.')
    if not ((0 <= discounts).all() and (discounts <= cap).all()):
        raise RuntimeError('Discount violates policy bounds.')
    first_discount = np.where(sample['h0'] == 'j', discounts[1], discounts[0])
    for observed, discount in ((sample['p1'], first_discount),
                               (sample['p2'], discounts[2]), (sample['p2'], discounts[3])):
        offer = observed * (1 - discount)
        if not ((0 <= offer).all() and (offer <= observed).all()):
            raise RuntimeError('Offered price violates its observed-price bounds.')
    return discounts, dict(converged=converged, objective=value,
                           no_discount_objective=float(zero_value), feasible_offers=True)


def take(sample, mask):
    return {key: value[mask] if isinstance(value, np.ndarray) else value
            for key, value in sample.items()}


def average_discount(h0, first_share, discounts):
    first_discount = np.where(h0 == 'j', discounts[1], discounts[0])
    expected_second = discounts[2] + first_share * (discounts[3] - discounts[2])
    return (first_discount + expected_second) / 2


def outcome_rows(sample, nodes, parameters, discounts):
    profit, cs, share = pricing.policy_objectives(sample, nodes, parameters, discounts)
    return dict(profit=profit, consumer_surplus=cs, total_welfare=profit+cs,
                average_discount=average_discount(sample['h0'], share, discounts))


def evaluate(rows, grid, parameters, scenario, *, restarts=True):
    nodes, node_bins, _ = grid
    sample = pricing.pack_group(rows, nodes, 0.)
    evaluation_weights = sample['post']
    # The firm uses a fixed population prior. Household posteriors determine
    # evaluation weights and the classification, never period-two price beliefs.
    fixed = dict(sample, post=np.broadcast_to(1 / len(nodes), evaluation_weights.shape))
    common, stats = fit_policy(fixed, nodes, parameters, scenario.cap, restarts=restarts)
    policies = [dict(regime='common', quintile='ALL', households=len(rows), **stats,
                     **dict(zip(OFFER_NAMES, common)))]
    common_outcomes = outcome_rows(sample, nodes, parameters, common)
    targeted_outcomes = {key: np.full(len(rows), np.nan) for key in common_outcomes}
    classifications = np.array([row['q'] for row in rows])
    for q in range(1, 6):
        members = classifications == q
        if not members.any():
            continue
        subgroup = take(sample, members)
        use_nodes = node_bins == q
        fixed_group = dict(subgroup, post=np.broadcast_to(
            1 / use_nodes.sum(), (members.sum(), use_nodes.sum())))
        targeted, stats = fit_policy(fixed_group, nodes[use_nodes], parameters,
                                     scenario.cap, restarts=restarts)
        policies.append(dict(regime='targeted', quintile=f'Q{q}', households=int(members.sum()),
                             **stats, **dict(zip(OFFER_NAMES, targeted))))
        for key, values in outcome_rows(subgroup, nodes, parameters, targeted).items():
            targeted_outcomes[key][members] = values

    def summarize(mask, history, quintile):
        result = dict(history=history, quintile=quintile, households=int(mask.sum()))
        for key, values in common_outcomes.items():
            common_value = float(values[mask].mean())
            targeted_value = float(targeted_outcomes[key][mask].mean())
            result[f'common_{key}'] = common_value
            result[f'targeted_{key}'] = targeted_value
            if key in METRICS:
                change = targeted_value - common_value
                result[f'dollar_change_{key}'] = change
                result[f'pct_change_{key}'] = 100 * change / abs(common_value) if common_value else np.nan
        return result

    group_records = []
    aggregate = [summarize(np.ones(len(rows), dtype=bool), 'ALL', 'ALL')]
    for history in HISTORIES:
        initial = sample['h0'] == history
        if initial.any():
            aggregate.append(summarize(initial, history, 'ALL'))
        for q in range(1, 6):
            mask = initial & (classifications == q)
            if mask.any():
                group_records.append(summarize(mask, history, f'Q{q}'))

    for policy in policies:
        policy['cap_binding_offers'] = int(np.isclose(
            [policy[key] for key in OFFER_NAMES], scenario.cap, atol=1e-7, rtol=0).sum())
        policy['offers'] = len(OFFER_NAMES)
    binding_share = sum(p['cap_binding_offers'] for p in policies) / sum(p['offers'] for p in policies)
    for row in aggregate:
        row['cap_binding_share'] = binding_share
    return group_records, aggregate, policies


def load_fit(fit_dir):
    fit_path = fit_dir / 'fit.json'
    estimates_path = fit_dir / 'point_estimates.csv'
    for path in (fit_path, estimates_path):
        require_data_path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
    fit = json.loads(fit_path.read_text())
    saved = fit['settings']
    if (fit.get('spec') != 'novelty_only' or fit.get('habit') is not False
            or not fit.get('converged') or fit.get('flavors') != pricing.FLAVORS
            or saved.get('no_price_control') is not False
            or saved.get('observation_mode') != 'observed_panel'):
        raise ValueError('Use the converged controlled three-flavor novelty-only observed-panel fit.')
    for name in ('sample', 'panel', 'flavors'):
        if not saved.get(name):
            raise ValueError(f'Fit metadata lacks {name}.')
        path = Path(saved[name]).resolve()
        require_data_path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        saved[name] = path

    import estimation as demand

    saved.setdefault("price_instrument", demand.LEGACY_PRICE_INSTRUMENT)

    settings = SimpleNamespace(**dict(saved, products_extra=None, max_households=None,
        household_dma_column='dma_cd', habit_weight=0., stock_measure=demand.DEFAULT_STOCK_MEASURE,
        stock_retention=demand.DEFAULT_STOCK_RETENTION))
    estimates = pricing.load_estimates(estimates_path)
    if 'price_control' not in estimates:
        raise ValueError('The controlled fit is missing its price_control coefficient.')
    frame, _ = demand.add_price_controls(demand.prepare_data(settings))
    if len(frame) != fit['weeks'] or frame['household_code'].nunique() != fit['households']:
        raise ValueError('Week or household counts differ from the saved fit.')
    return pricing.load_weeks(frame, True, settings.capacity), estimates


def run_scenarios(weekly, estimates, scenarios, args):
    group_records, aggregate, policies, cutoffs, audit_records = [], [], [], [], []
    baseline_classification = None
    for scenario in scenarios:
        print(f'Running {scenario.name}', flush=True)
        p = policy_parameters(estimates, scenario)
        gamma_points = args.gamma_points * (2 if scenario.name == 'finer_grid' else 1)
        alpha_points = args.alpha_points * (2 if scenario.name == 'finer_grid' else 1)
        grid = pricing.create_type_grid(p, gamma_points, alpha_points, retained_mass=scenario.retained_mass)
        uses_baseline_grid = scenario.name in ('baseline', 'alpha_median', 'cap_0.2', 'cap_0.4',
                                               'fewer_starts')
        if uses_baseline_grid and baseline_classification is not None:
            rows, counts = baseline_classification
        else:
            counts = {}
            windows = pricing.iter_household_windows(
                weekly, args.min_training_weeks, args.max_training_weeks,
                args.max_households, focal=scenario.focal, counts=counts,
                required_focals=pricing.FLAVORS if args.all else None)
            rows = classify(windows, p, grid)
            if uses_baseline_grid:
                baseline_classification = rows, counts
        by_group, totals, offers = evaluate(rows, grid, p, scenario,
                                            restarts=scenario.name != 'fewer_starts')
        calibration = dict(asdict(scenario), pricing_alpha=p['alpha_mean'], gamma_sd=p['sd_novelty'],
                           gamma_points_per_quintile=gamma_points, alpha_points=alpha_points)
        for target, records in ((group_records, by_group), (aggregate, totals), (policies, offers)):
            target.extend(dict(calibration, **record) for record in records)
        bin_counts = np.bincount([row['q'] for row in rows], minlength=6)
        represented = {f'classified_q{q}': int(bin_counts[q]) for q in range(1, 6)}
        audit_records.append(dict(calibration, eligible_households=len(rows), **counts, **represented))
        probabilities = (1 - scenario.retained_mass) / 2 + np.arange(6) * scenario.retained_mass / 5
        limits = p['mean_novelty'] + p['sd_novelty'] * norm.ppf(probabilities)
        for index in range(5):
            cutoffs.append(dict(calibration, quintile=f'Q{index+1}', gamma_low=limits[index],
                                gamma_high=limits[index+1], percentile_low=probabilities[index],
                                percentile_high=probabilities[index+1]))
    return tuple(pd.DataFrame(records) for records in
                 (group_records, aggregate, policies, cutoffs, audit_records))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--all', action='store_true', help='Run all five appendix checks.')
    parser.add_argument('--focal', choices=pricing.FLAVORS, default='plain')
    parser.add_argument('--alpha', default='mean', help='mean, median, or a negative coefficient')
    parser.add_argument('--dispersion', type=float, default=1.)
    parser.add_argument('--retained-mass', type=float, default=.90)
    parser.add_argument('--cap', type=float, default=1.)
    parser.add_argument('--gamma-points', type=int, default=5)
    parser.add_argument('--alpha-points', type=int, default=5)
    parser.add_argument('--min-training-weeks', type=int, default=6)
    parser.add_argument('--max-training-weeks', type=int, default=16)
    parser.add_argument('--max-households', type=int)
    args = parser.parse_args()
    if (not np.isfinite(args.dispersion) or args.dispersion <= 0
            or not 0 < args.retained_mass <= 1 or not 0 <= args.cap <= 1
            or min(args.gamma_points, args.alpha_points, args.min_training_weeks) < 1
            or args.max_training_weeks < args.min_training_weeks
            or (args.max_households is not None and args.max_households < 1)):
        parser.error('Invalid dispersion, trimming, cap, grid, or training window.')
    if args.alpha not in {'mean', 'median'}:
        try:
            alpha = float(args.alpha)
            if not np.isfinite(alpha) or alpha >= 0:
                raise ValueError
        except ValueError:
            parser.error('--alpha must be mean, median, or a finite negative number.')
    if args.all and (args.focal, args.alpha, args.dispersion, args.retained_mass, args.cap) != (
            BASELINE.focal, BASELINE.alpha, BASELINE.dispersion, BASELINE.retained_mass, BASELINE.cap):
        parser.error('Use --all for the standard suite or select the calibration for one run.')
    return args


def main():
    args = parse_args()
    require_server()
    require_data_path(args.fit_dir)
    require_data_path(args.output)
    if args.output.exists():
        raise FileExistsError(f'Choose a new output directory: {args.output}')
    weekly, estimates = load_fit(args.fit_dir.resolve())
    if args.all:
        scenarios = [*scenario_suite(), replace(BASELINE, name='finer_grid'),
                     replace(BASELINE, name='fewer_starts')]
    else:
        scenarios = [Scenario('custom', args.focal, args.alpha, args.dispersion, args.retained_mass, args.cap)]
    frames = run_scenarios(weekly, estimates, scenarios, args)
    args.output.mkdir(parents=True)
    from appendix_exhibits import write_outputs
    write_outputs(args.output, *frames, all_scenarios=args.all)
    run_settings = {key: value for key, value in vars(args).items() if key not in {'fit_dir', 'output'}}
    (args.output / 'run_settings.json').write_text(json.dumps(run_settings, indent=2) + '\n')
    print(f'Aggregate results written to {args.output}', flush=True)


if __name__ == '__main__':
    main()
