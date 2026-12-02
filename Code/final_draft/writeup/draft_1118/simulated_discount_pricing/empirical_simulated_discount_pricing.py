"""Two-period plain-yogurt pricing calibrated with observed baseline menus."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, ndtri

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / 'Code/privacy'))
from server_data_policy import require_data_path, require_server

HISTORIES = ('j', '0')
DECISIONS = ('period1_initially_inside', 'period1_initially_outside',
             'period2_after_inside', 'period2_after_outside')
METRICS = ('revenue', 'profit', 'consumer_surplus', 'total_welfare')
PRICE_COLUMNS = ['week', 'store_code_uc', 'price_plain']
FALLBACK_FLAG = 'zero_week_market_price'


# =============================================================================
# 1. FITTED PREFERENCES AND BINARY DEMAND
# =============================================================================

@dataclass(frozen=True)
class Demand:
    beta: float
    alpha: float
    gamma_mean: float
    gamma_sd: float
    q_after_yogurt: float = -1.0
    switching_to_outside: bool = False


def read_estimates(path, *, focal_flavor="plain"):
    table = pd.read_csv(path).set_index('parameter', verify_integrity=True)
    p = table['estimate']
    if 'mean_own_stock' in p or 'gamma_mean_gap' in p:
        raise ValueError('Supply estimates from the normal novelty-only model.')
    demand = Demand(float(p['inside_constant'] + p[f'beta_{focal_flavor}']),
                    float(-np.exp(p['mu_log_minus_alpha'] + .5*p['sd_log_minus_alpha']**2)),
                    float(p['mean_novelty']), float(p['sd_novelty']))
    if (not np.isfinite(list(vars(demand).values())).all() or demand.alpha >= 0
            or demand.gamma_sd < 0 or p['sd_log_minus_alpha'] < 0):
        raise ValueError('Invalid fitted price or switching parameters.')
    return demand, 'price_control' in p


def build_trimmed_empirical_population(demand, points_per_quintile):
    """Use the original equal-weight midpoint rule over fitted percentiles."""
    percentiles = .05 + (np.arange(5 * points_per_quintile) + .5) * (.18 / points_per_quintile)
    gamma = demand.gamma_mean + demand.gamma_sd * ndtri(percentiles)
    quintile = np.repeat(np.arange(1, 6), points_per_quintile)
    weight = np.full(gamma.size, 1 / gamma.size)
    return gamma, quintile, weight


def inside_utility(price, history, gamma, demand):
    previous_yogurt = history == 'j'
    history_weight = demand.q_after_yogurt if previous_yogurt else 1.0
    return demand.beta + demand.alpha * price + gamma * history_weight


def outside_utility(history, gamma, demand):
    """Switching into the outside option pays gamma after an inside purchase."""
    return gamma if demand.switching_to_outside and history == 'j' else 0.


def share(price, history, gamma, demand):
    inside = inside_utility(price, history, gamma, demand)
    outside = outside_utility(history, gamma, demand)
    return expit(inside - outside)


def surplus(price, history, gamma, demand):
    inside = inside_utility(price, history, gamma, demand)
    outside = outside_utility(history, gamma, demand)
    # Use both utility levels. Subtracting outside utility before taking the
    # logsum would remove a history-dependent term from experienced welfare.
    return np.logaddexp(outside, inside) / (-demand.alpha)


# =============================================================================
# 2. ONE DIRECT STORE MENU PER WEEK AND CONSECUTIVE BASELINE PRICE PAIRS
# =============================================================================

def collect_store_week_prices(chunks, *, focal_flavor="plain"):
    """Collapse repeats within and across CSV chunks before constructing pairs."""
    price_column = f"price_{focal_flavor}"
    columns = ["week", "store_code_uc", price_column]
    observed = []
    counts = dict(input_rows=0, invalid_price_rows=0, missing_menu_key_rows=0,
                  market_fallback_rows_excluded=0)
    for chunk in chunks:
        counts['input_rows'] += len(chunk)
        prices = pd.to_numeric(chunk[price_column], errors='coerce')
        valid = np.isfinite(prices) & (prices > 0)
        counts['invalid_price_rows'] += int((~valid).sum())
        keys = chunk[['week', 'store_code_uc']].notna().all(axis=1)
        counts['missing_menu_key_rows'] += int((valid & ~keys).sum())
        fallback = pd.Series(False, index=chunk.index)
        if FALLBACK_FLAG in chunk:
            # Older input tables may lack the flag. Current estimator exports it.
            flags = chunk[FALLBACK_FLAG].astype('string').str.lower()
            if not flags.dropna().isin(['true', 'false', '1', '0']).all():
                raise ValueError(f'Invalid {FALLBACK_FLAG} values.')
            fallback = flags.isin(['true', '1'])
        eligible = valid & keys & ~fallback
        counts['market_fallback_rows_excluded'] += int((valid & keys & fallback).sum())
        selected = chunk.loc[eligible, columns].copy()
        selected[price_column] = prices[eligible]
        selected['week'] = pd.to_datetime(selected['week'], errors='raise')
        observed.append(selected.drop_duplicates())

    if not observed:
        raise ValueError('The price input has no rows.')
    menus = pd.concat(observed, ignore_index=True).drop_duplicates()
    if menus.empty:
        raise ValueError('No valid directly observed store-week prices.')
    if menus.duplicated(['store_code_uc', 'week']).any():
        raise ValueError(f'Conflicting {focal_flavor} prices within an observed store-week.')
    counts['valid_unique_store_weeks'] = len(menus)
    return menus, counts


def build_price_environments(menus, limit=None, allow_same_price_fallback=False,
                             *, focal_flavor="plain"):
    """Match adjacent calendar weeks at the same store and count identical pairs."""
    price_column = f"price_{focal_flavor}"
    earlier = menus.rename(columns={price_column: 'baseline_period1'})
    later = menus.rename(columns={price_column: 'baseline_period2'}).copy()
    later['week'] -= pd.Timedelta(days=7)
    pairs = earlier.merge(later, on=['store_code_uc', 'week'], validate='one_to_one')
    method = 'consecutive_store_weeks'
    if pairs.empty:
        if not allow_same_price_fallback:
            raise ValueError('No consecutive store-week pairs. Investigate coverage or explicitly '
                             'allow the same observed price in both periods.')
        pairs = earlier.assign(baseline_period2=earlier['baseline_period1'])
        method = 'same_observed_price_both_periods'
    keys = ['baseline_period1', 'baseline_period2']
    exact = pairs.groupby(keys, sort=True).size().rename('source_pairs').reset_index()
    selected = exact.copy()
    selected['represented_pairs'] = selected['source_pairs']
    if limit is not None and len(exact) > limit:
        # Partition the empirical pair ranks into equal-sized intervals. Select
        # each interval's middle pair, preserving the two observed prices together.
        edges = np.linspace(0, len(pairs), limit + 1, dtype=int)
        midpoint = (edges[:-1] + edges[1:] - 1) // 2
        indices = np.searchsorted(exact['source_pairs'].cumsum(), midpoint, side='right')
        selected = exact.iloc[indices].assign(represented_pairs=np.diff(edges))
        selected = selected.groupby([*keys, 'source_pairs'], as_index=False)['represented_pairs'].sum()
    selected['environment_id'] = np.arange(1, len(selected) + 1)
    selected['weight'] = selected['represented_pairs'] / len(pairs)
    return exact, selected, method


def read_weekly_prices(path):
    header = pd.read_csv(path, nrows=0)
    columns = PRICE_COLUMNS + ([FALLBACK_FLAG] if FALLBACK_FLAG in header else [])
    return collect_store_week_prices(pd.read_csv(path, usecols=columns, dtype={"store_code_uc": "string"}, chunksize=200_000))


def reconstruct_weekly_prices(fit, *, resolved_flavors=None, focal_flavor="plain"):
    """Recover the estimator's retained price menus in memory on the server."""
    settings = dict(fit['settings'])
    if fit.get('spec') != 'novelty_only' or not fit.get('converged'):
        raise ValueError('Pass a completed, converged novelty-only fit.')
    if fit.get('flavors') != ['other', 'berry', 'plain']:
        raise ValueError('Pass the three-flavor novelty-only fit.')
    for field in ('sample', 'flavors', 'panel'):
        if not settings.get(field):
            raise ValueError(f'The saved fit lacks {field}. Supply a server weekly_inputs.csv instead.')
        settings[field] = Path(settings[field])
        require_data_path(settings[field])
    sys.path.insert(0, str(ROOT / 'Code/final_simple/demand'))
    import estimation
    settings.setdefault('price_instrument', estimation.LEGACY_PRICE_INSTRUMENT)
    settings.update(products_extra=None, max_households=None, household_dma_column='dma_cd',
                    habit_weight=0., stock_measure=estimation.DEFAULT_STOCK_MEASURE,
                    stock_retention=estimation.DEFAULT_STOCK_RETENTION)
    frame = estimation.prepare_data(SimpleNamespace(**settings), resolved_flavors=resolved_flavors)
    if len(frame) != fit['weeks'] or frame['household_code'].nunique() != fit['households']:
        raise ValueError('Reconstructed household or week totals differ from the saved fit.')
    columns = ["week", "store_code_uc", f"price_{focal_flavor}"]
    if FALLBACK_FLAG in frame:
        columns.append(FALLBACK_FLAG)
    return collect_store_week_prices([frame[columns]], focal_flavor=focal_flavor)


# =============================================================================
# 3. BACKWARD INDUCTION WITH CONSTRAINED DISCOUNTS
# =============================================================================

def optimize_price(base, cap, alpha, tolerance, grid_points, objective):
    """Search the discount-induced price interval, then refine all grid peaks."""
    low, high = base * (1 - cap), base
    # Always consider the no-discount price and both ends of the feasible set.
    grid = np.linspace(low, high, grid_points if low < high else 1)
    values = objective(grid)
    best_grid = int(np.argmax(values))
    price, value = float(grid[best_grid]), float(values[best_grid])
    peaks = np.flatnonzero((values[1:-1] >= values[:-2]) &
                           (values[1:-1] >= values[2:]) &
                           ((values[1:-1] > values[:-2]) | (values[1:-1] > values[2:]))) + 1
    # Refine the boundary intervals too. A maximum can lie just inside a bound.
    if len(grid) > 1:
        intervals = [(grid[0], grid[1]), (grid[-2], grid[-1])]
        intervals.extend((grid[i-1], grid[i+1]) for i in peaks)
        for left, right in intervals:
            if abs(alpha) * (right - left) <= tolerance:
                continue
            optimum = minimize_scalar(lambda p: -float(objective(np.array([p]))[0]),
                                      bounds=(left, right), method='bounded',
                                      options={'xatol': tolerance})
            if optimum.success and -optimum.fun > value:
                price, value = float(optimum.x), float(-optimum.fun)
    discount = (base - price) / base
    if not (low <= price <= high and -1e-12 <= discount <= cap + 1e-12):
        raise RuntimeError('Computed policy violates the discount bounds.')
    if value + 1e-12 < max(values[best_grid], objective(np.array([base]))[0]):
        raise RuntimeError('Computed policy is worse than the grid or zero-discount benchmark.')
    diagnostic = dict(best_grid_price=float(grid[best_grid]), best_grid_objective=float(values[best_grid]),
                      objective=value, refined_minus_grid=value-float(values[best_grid]),
                      price_distance_from_grid=abs(price-grid[best_grid]),
                      grid_step=(high-low)/max(len(grid)-1, 1), at_discount_cap=abs(price-low) <= tolerance,
                      at_zero_discount=abs(price-high) <= tolerance)
    return price, discount, diagnostic


def solve_policy(gamma, weights, demand, baseline1, baseline2, cap, tolerance, grid_points,
                 *, mixture_continuation=False):
    """Solve the fixed-weight terminal policies, then price for persistent types.

    The mixture_continuation option reproduces archived product-of-averages runs.
    """
    weights = weights / weights.sum()
    decisions = {}
    for history, decision in zip(HISTORIES, DECISIONS[2:]):
        def terminal_objective(prices):
            return (prices[:, None] * share(prices[:, None], history, gamma, demand)) @ weights

        decisions[decision] = optimize_price(baseline2, cap, demand.alpha, tolerance,
                                             grid_points, terminal_objective)

    inside_price, outside_price = [decisions[decision][0] for decision in DECISIONS[2:]]
    terminal_inside = inside_price * share(inside_price, 'j', gamma, demand)
    terminal_outside = outside_price * share(outside_price, '0', gamma, demand)
    if mixture_continuation:
        # Historical comparison only. The production objective keeps both
        # continuation vectors until after weighting the full profit by type.
        terminal_inside = weights @ terminal_inside
        terminal_outside = weights @ terminal_outside
    for history, decision in zip(HISTORIES, DECISIONS[:2]):
        def first_objective(prices):
            prices = prices[:, None]
            probability = share(prices, history, gamma, demand)
            return (terminal_outside + probability * (prices + terminal_inside-terminal_outside)) @ weights

        decisions[decision] = optimize_price(baseline1, cap, demand.alpha, tolerance,
                                             grid_points, first_objective)
    return decisions


def evaluate_policy(gamma, weights, demand, history, decisions):
    """Integrate all histories analytically for each persistent consumer type."""
    first = decisions[DECISIONS[HISTORIES.index(history)]][0]
    inside, outside = [decisions[decision][0] for decision in DECISIONS[2:]]
    probability = share(first, history, gamma, demand)
    revenue = (probability * first + probability * inside * share(inside, 'j', gamma, demand)
               + (1 - probability) * outside * share(outside, '0', gamma, demand))
    cs = (surplus(first, history, gamma, demand) + probability * surplus(inside, 'j', gamma, demand)
          + (1 - probability) * surplus(outside, '0', gamma, demand))
    weights = weights / weights.sum()
    return dict(revenue=float(weights @ revenue), profit=float(weights @ revenue),
                consumer_surplus=float(weights @ cs), total_welfare=float(weights @ (cs + revenue)))


# =============================================================================
# 4. APPLY BOTH POLICIES TO THE SAME TYPE NODES AND BASELINE ENVIRONMENTS
# =============================================================================

def run_exercise(environments, demand, points, cap, tolerance, grid_points,
                 *, mixture_continuation=False):
    gamma, quintile, weights = build_trimmed_empirical_population(demand, points)
    policy_rows, welfare_rows, optimization_rows = [], [], []
    for env in environments.itertuples(index=False):
        source = dict(environment_id=env.environment_id, environment_weight=env.weight)
        options = (env.baseline_period1, env.baseline_period2, cap, tolerance, grid_points)
        common = solve_policy(gamma, weights, demand, *options,
                              mixture_continuation=mixture_continuation)
        policies = {'ALL': common}
        for group in range(1, 6):
            members = quintile == group
            targeted = solve_policy(gamma[members], weights[members], demand, *options,
                                    mixture_continuation=mixture_continuation)
            policies[f'Q{group}'] = targeted
            for decision in DECISIONS[2:]:
                common_at_group = evaluate_terminal(gamma[members], weights[members], demand,
                                                    decision, common[decision][0])
                if targeted[decision][2]['objective'] + 1e-9 < common_at_group:
                    raise RuntimeError('Targeted terminal objective is below the feasible common policy.')
            for history in HISTORIES:
                common_values = evaluate_policy(gamma[members], weights[members], demand, history, common)
                targeted_values = evaluate_policy(gamma[members], weights[members], demand, history, targeted)
                welfare_rows.append(dict(source, history=history, quintile=f'Q{group}',
                    **{f'{regime}_{metric}': value
                       for regime, values in [('common', common_values), ('targeted', targeted_values)]
                       for metric, value in values.items()}))
        for label, policy in policies.items():
            for decision, (price, discount, diagnostic) in policy.items():
                # Policy construction solves period two first. Use the name to
                # recover the correct baseline when writing period-level output.
                baseline = env.baseline_period1 if decision in DECISIONS[:2] else env.baseline_period2
                key = dict(source, regime='common' if label == 'ALL' else 'targeted',
                           quintile=label, decision=decision, baseline_price=baseline)
                policy_rows.append(dict(key, price=price, discount_percent=100*discount))
                optimization_rows.append(dict(key, discount_percent=100*discount,
                                              optimized_price=price, **diagnostic))
    return tuple(pd.DataFrame(rows) for rows in (policy_rows, welfare_rows, optimization_rows))


def evaluate_terminal(gamma, weights, demand, decision, price):
    history = HISTORIES[DECISIONS[2:].index(decision)]
    return float(price * np.average(share(price, history, gamma, demand), weights=weights))


def welfare_summary(values, groups):
    """Give each quintile mass 1/5 and each initial state mass 1/2."""
    data = values.copy()
    data['weight'] = data['environment_weight'] / 10
    columns = [f'{regime}_{metric}' for regime in ('common', 'targeted') for metric in METRICS]
    if groups:
        summary = data.groupby(groups, sort=False)[columns].agg(
            lambda values: np.average(values, weights=data.loc[values.index, 'weight'])).reset_index()
    else:
        summary = pd.DataFrame([{key: np.average(data[key], weights=data['weight']) for key in columns}])
    for metric in METRICS:
        baseline = summary[f'common_{metric}']
        change = summary[f'targeted_{metric}'] - baseline
        summary[f'dollar_change_{metric}'] = change
        summary[f'pct_change_{metric}'] = 100 * change / baseline.abs().where(baseline != 0)
    return summary


# =============================================================================
# 5. EMPIRICAL ENTRY POINT (RESEARCH SERVER ONLY)
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--weekly-input', type=Path, help='Server weekly_inputs.csv')
    source.add_argument('--fit-dir', type=Path, help='Rebuild the completed novelty-only fit in memory')
    parser.add_argument('--estimates', type=Path, help='Server estimates.csv or point_estimates.csv')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--points-per-quintile', type=int, default=25)
    parser.add_argument('--max-discount', type=float, default=1.)
    parser.add_argument('--price-environments', type=int, default=100,
                        help='Maximum observed pair representatives. Use 0 for all unique pairs.')
    parser.add_argument('--tolerance', type=float, default=1e-8, help='Absolute price tolerance in dollars')
    parser.add_argument('--grid-points', type=int, default=1001)
    parser.add_argument('--allow-same-price-fallback', action='store_true')
    args = parser.parse_args()
    if args.weekly_input is not None and args.estimates is None:
        parser.error('--weekly-input requires --estimates.')
    if (args.points_per_quintile < 1 or args.price_environments < 0 or args.grid_points < 3
            or not 0 <= args.max_discount <= 1 or not 0 < args.tolerance < np.inf):
        parser.error('Check integration points, environment limit, grid, discount cap and tolerance.')
    return args


def main():
    args = parse_args()
    require_server()
    for path in (args.weekly_input, args.fit_dir, args.estimates, args.output):
        if path is not None:
            require_data_path(path)
    if args.output.exists():
        raise FileExistsError(f'Choose a new output directory: {args.output}')
    if args.fit_dir:
        require_data_path(args.fit_dir / 'fit.json')
    estimates_path = args.estimates or args.fit_dir / 'estimates.csv'
    require_data_path(estimates_path)
    demand, controlled = read_estimates(estimates_path)
    if args.fit_dir:
        fit = json.loads((args.fit_dir / 'fit.json').read_text())
        if controlled == fit['settings']['no_price_control']:
            raise ValueError('Price-control flag disagrees with the saved estimates.')
        menus, counts = reconstruct_weekly_prices(fit)
    else:
        menus, counts = read_weekly_prices(args.weekly_input)
    exact, environments, method = build_price_environments(
        menus, args.price_environments or None, args.allow_same_price_fallback)
    print(f'Observed store-weeks: {len(menus):,}. Price environments: {len(environments):,} ({method}).', flush=True)
    policy, welfare, diagnostics = run_exercise(environments, demand, args.points_per_quintile,
                                                 args.max_discount, args.tolerance, args.grid_points)
    args.output.mkdir(parents=True)
    from simulated_discount_outputs import write_results
    write_results(args.output, menus, counts, exact, environments, method, policy, welfare,
                  diagnostics, demand, controlled, args)
    print(f'Results written to {args.output}', flush=True)


if __name__ == '__main__':
    main()
