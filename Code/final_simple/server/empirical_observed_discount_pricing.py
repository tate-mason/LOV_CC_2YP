#!/usr/bin/env python3
"""
EMPIRICAL PRICING: REAL PURCHASE HISTORIES + REAL PRICE-BASED DISCOUNTS
=============================================================================
Purpose
-------
Use REAL Nielsen household-week purchases and observed plain-yogurt prices to
compare two counterfactual two-period discount policies:

    COMMON:   The firm observes purchase history (plain versus outside), but
              not the household's inferred switching quintile. One discount
              schedule applies to all households, conditional on history.

    TARGETED: The firm additionally observes an estimated switching quintile
              (Q1--Q5), inferred only from PRE-POLICY shopping behavior.
              It selects a discount schedule by quintile and history.

For BOTH policies, actual observed prices are the starting point:

    OFFERED PRICE = OBSERVED PLAIN PRICE * (1 - DISCOUNT)

Discounts are restricted to 0%--100%. The firm never marks up observed prices.

CRITICAL DISTINCTIONS
---------------------
* Household histories and both weeks' baseline prices come from actual data.
* Switching types are NOT observed. A three-flavor + no-yogurt purchase model
  generates posterior gamma probabilities from training weeks BEFORE the two
  counterfactual evaluation weeks. We classify the largest posterior quintile.
* We do NOT mechanically hold observed period-one or period-two purchase
  decisions fixed after changing prices. Expected logit choices under each
  offer determine profit, consumer surplus, and the next counterfactual state.
* Observed period-one/two outcomes are saved only as AGGREGATE diagnostics.
* For continuity with the supplied theory code, policy optimization uses the
  STYLIZED BINARY plain-vs-all utility with gamma*q(h), NOT the identical
  three-flavor demand model. The empirical novelty index (0--1) and q(h)
  (-1,+1) do not have the same scale. The welfare results are illustrative,
  NOT a fully identified structural policy experiment.
* All output files are AGGREGATED; no household IDs are written.
* Both periods are weighted equally. Marginal cost defaults to zero.
* For price-controlled fits, fitted control-function residuals are included
  at their observed values in the posterior and held fixed in the pricing
  utility. This is a maintained structural counterfactual assumption.

INPUTS
------
--weekly-input: estimation.py output weekly_inputs.csv
   Required: household_code, week, plain, berry, other,
             price_plain, price_berry, price_other
   Optional: outside, novelty_plain, novelty_berry, novelty_other,
             cf_plain, cf_berry, cf_other

--estimates:   estimation.py output estimates.csv (or point_estimates.csv)
   Requires the 'heterogeneous' novelty-only specification, with parameters:
   inside_constant, beta_berry, beta_plain, mu_log_minus_alpha,
   sd_log_minus_alpha, mean_novelty, sd_novelty
   If price_control is present, corresponding cf_* columns are REQUIRED.

EXAMPLE
-------
python empirical_observed_discount_pricing.py \\
    --weekly-input /secure/fits/novelty_only/weekly_inputs.csv \\
    --estimates /secure/fits/novelty_only/estimates.csv \\
    --output /secure/results/observed_discount_pricing

Quick test on small data: --max-households 100 --min-training-weeks 2

OUTPUTS (no identifying data)
-----------------------------
policy_discounts.csv    Discount percentages for common/targeted regime
welfare_by_group.csv    Aggregate dollar outcomes and percentage differences
aggregate_summary.csv  Whole-sample aggregate welfare/profit by regime
observed_paths.csv     Aggregate observed-path counts (NOT counterfactual paths)
quintile_diagnostics.csv Posterior assignment counts and mean confidence
run_notes.txt          Assumptions and diagnostics

Python dependencies: numpy, pandas, scipy.
"""

# =============================================================================
# 1. EDITABLE PARAMETERS AND IMPORTS
# =============================================================================

import argparse
from pathlib import Path
import sys
import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import norm

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / 'Code/privacy'))
from server_data_policy import require_data_path, require_server

FLAVORS = ['other', 'berry', 'plain']
REQUIRED = ['household_code', 'week', 'plain', 'berry', 'other',
            'price_plain', 'price_berry', 'price_other']


# =============================================================================
# 2. READ DATA AND ESTIMATED COEFFICIENTS
# =============================================================================

def load_estimates(path):
    table = pd.read_csv(path)
    if not {'parameter', 'estimate'}.issubset(table.columns):
        raise ValueError('Estimates file must have columns parameter and estimate.')
    p = dict(zip(table['parameter'], pd.to_numeric(table['estimate'])))
    needed = ['inside_constant', 'beta_berry', 'beta_plain',
              'mu_log_minus_alpha', 'sd_log_minus_alpha',
              'mean_novelty', 'sd_novelty']
    missing = [name for name in needed if name not in p]
    if missing:
        raise ValueError('Needs the novelty-only heterogeneous model; missing ' + str(missing))
    if 'mean_own_stock' in p or 'gamma_mean_gap' in p:
        raise ValueError('This script requires novelty-only heterogeneous demand, not a stock/mixture model.')
    if p['sd_novelty'] <= 0 or p['sd_log_minus_alpha'] < 0:
        raise ValueError('Invalid estimated standard deviations.')
    p['alpha_mean'] = -math.exp(p['mu_log_minus_alpha'] + 0.5 * p['sd_log_minus_alpha']**2)
    p['beta_binary'] = p['inside_constant'] + p['beta_plain']
    return p


def load_weeks(weekly_input, has_control, capacity):
    if isinstance(weekly_input, pd.DataFrame):
        columns = [*REQUIRED, 'outside', *('novelty_' + f for f in FLAVORS),
                   *('cf_' + f for f in FLAVORS)]
        data = weekly_input.loc[:, weekly_input.columns.intersection(columns)].copy()
        data['household_code'] = data['household_code'].astype('string')
    else:
        data = pd.read_csv(weekly_input, dtype={'household_code': 'string'})
    missing = sorted(set(REQUIRED) - set(data.columns))
    if missing:
        raise ValueError('Missing weekly_inputs columns: ' + str(missing))
    data['week'] = pd.to_datetime(data['week'], errors='raise')
    if data[['household_code', 'week']].isna().any().any():
        raise ValueError('Missing household_code or week.')
    if data.duplicated(['household_code', 'week']).any():
        raise ValueError('Duplicate household/week observations.')
    for col in FLAVORS:
        data[col] = pd.to_numeric(data[col], errors='raise')
        if (data[col].isna() | (data[col] < 0) |
            ~np.isclose(data[col], np.round(data[col]))).any():
            raise ValueError('Invalid quantity in ' + col)
    for col in ['price_' + f for f in FLAVORS]:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    if 'outside' not in data:
        data['outside'] = np.maximum(capacity - data[FLAVORS].sum(axis=1), 0)
    else:
        data['outside'] = pd.to_numeric(data['outside'], errors='raise')
    if (data['outside'].isna() | (data['outside'] < 0)).any():
        raise ValueError('Invalid outside counts.')
    for f in FLAVORS:
        col = 'novelty_' + f
        if col not in data:
            raise ValueError('Expected novelty columns from estimation.py: ' + col)
        data[col] = pd.to_numeric(data[col], errors='raise')
    if has_control:
        missing_control = ['cf_' + f for f in FLAVORS if 'cf_' + f not in data]
        if missing_control:
            raise ValueError('Price-controlled fit needs matching cf_* columns: ' + str(missing_control))
        for f in FLAVORS:
            data['cf_' + f] = pd.to_numeric(data['cf_' + f], errors='raise')
            if not np.isfinite(data['cf_' + f]).all():
                raise ValueError('Invalid control residual for ' + f)
    else:
        for f in FLAVORS:
            data['cf_' + f] = 0.0
    data = data.sort_values(['household_code', 'week'], kind='stable').reset_index(drop=True)
    data['plain_state'] = np.where(data['plain'] > 0, 'j', '0')
    data['yogurt_count'] = data[FLAVORS].sum(axis=1)
    return data


# =============================================================================
# 3. ACTUAL OBSERVATIONS: PRE-POLICY TRAINING + TWO EVALUATION WEEKS
# =============================================================================

def create_household_windows(data, min_training, max_training, max_households=None):
    """Pick first eligible STRICTLY ADJACENT 2-week evaluation window per HH.

    The last training observation is h0, and evaluation observations are t1,t2.
    Uses ONLY training observations (weeks strictly earlier than t1) for type
    inference. Never uses post-policy purchases in the quintile assignment.
    """
    windows = []
    counts = {'households_seen': 0, 'insufficient_training_or_no_window': 0,
              'missing_plain_price': 0}
    for household, group in data.groupby('household_code', sort=False):
        counts['households_seen'] += 1
        g = group.reset_index(drop=True)
        selected = None
        # Require h0/t1/t2 in consecutive calendar weeks, where h0 is the
        # final observed PRE-policy week. Other training weeks can be spaced.
        for start in range(min_training, len(g) - 1):
            h0 = g.iloc[start - 1]
            t1 = g.iloc[start]
            t2 = g.iloc[start + 1]
            if ((t1['week'] - h0['week']).days != 7 or
                (t2['week'] - t1['week']).days != 7):
                continue
            if not (np.isfinite(t1['price_plain']) and t1['price_plain'] > 0 and
                    np.isfinite(t2['price_plain']) and t2['price_plain'] > 0):
                counts['missing_plain_price'] += 1
                continue
            training = g.iloc[max(0, start - max_training):start].copy()
            if len(training) < min_training:
                continue
            selected = (training, h0, t1, t2)
            break
        if selected is None:
            counts['insufficient_training_or_no_window'] += 1
            continue
        training, h0, t1, t2 = selected
        windows.append(dict(household=str(household), training=training,
                            h0=h0['plain_state'],
                            p1=float(t1['price_plain']), p2=float(t2['price_plain']),
                            cf1=float(t1['cf_plain']), cf2=float(t2['cf_plain']),
                            actual_h1=t1['plain_state'], actual_h2=t2['plain_state'],
                            training_weeks=len(training)))
        if max_households is not None and len(windows) >= max_households:
            break
    if not windows:
        raise ValueError('No eligible household windows. Try --min-training-weeks 2; '
                         'inspect missing plain prices or nonconsecutive panel weeks.')
    return windows, counts


# =============================================================================
# 4. INFER EACH HOUSEHOLD'S QUINTILE FROM PAST REAL PURCHASES
# =============================================================================

def create_type_grid(p, gamma_points=5, alpha_points=5):
    """Equal-weight nodes per quintile of the central 90% gamma distribution.

    The alpha grid spans the full fitted lognormal using equal-probability
    midpoints. Gamma and alpha are integrated jointly for household posteriors.
    """
    gamma_nodes = []
    quintile_id = []
    for q in range(5):
        for k in range(gamma_points):
            percentile = 0.05 + (q + (k + 0.5) / gamma_points) * 0.18
            gamma_nodes.append(p['mean_novelty'] + p['sd_novelty'] * norm.ppf(percentile))
            quintile_id.append(q + 1)
    gamma_nodes = np.asarray(gamma_nodes)
    quintile_id = np.asarray(quintile_id)
    u = (np.arange(alpha_points) + .5) / alpha_points
    alpha_nodes = -np.exp(p['mu_log_minus_alpha'] + p['sd_log_minus_alpha'] * norm.ppf(u))
    return gamma_nodes, quintile_id, alpha_nodes


def infer_gamma_posterior(training, p, gamma_nodes, alpha_nodes):
    """Bayesian posterior on gamma integration nodes using only pre-policy data.

    Multinomial count likelihood: product_t product_j P(j|gamma,alpha)^count.
    The multinomial coefficient drops because it is parameter-independent.
    """
    counts = training[FLAVORS + ['outside']].to_numpy(float)
    prices = training[['price_' + f for f in FLAVORS]].to_numpy(float)
    novelty = training[['novelty_' + f for f in FLAVORS]].to_numpy(float)
    residual = training[['cf_' + f for f in FLAVORS]].to_numpy(float)
    available = np.isfinite(prices) & (prices > 0)
    if ((counts[:, :3] > 0) & ~available).any():
        raise ValueError('Purchased flavor has no covered price in training history.')
    beta = np.array([p['inside_constant'],
                     p['inside_constant'] + p['beta_berry'],
                     p['inside_constant'] + p['beta_plain']])
    control = p.get('price_control', 0.0)
    base = beta[None, :] + control * residual
    log_gamma = np.zeros(len(gamma_nodes))
    for k, gamma in enumerate(gamma_nodes):
        ll_alpha = np.empty(len(alpha_nodes))
        for a, alpha in enumerate(alpha_nodes):
            inside_v = base + gamma * novelty + alpha * np.where(available, prices, 0)
            inside_v = np.where(available, inside_v, -np.inf)
            v = np.column_stack([inside_v, np.zeros(len(training))])
            log_prob = v - logsumexp(v, axis=1, keepdims=True)
            ll_alpha[a] = np.sum(counts * np.where(counts > 0, log_prob, 0))
        log_gamma[k] = logsumexp(ll_alpha) - np.log(len(alpha_nodes))
    probs = np.exp(log_gamma - logsumexp(log_gamma))
    return probs


def assign_quintiles(windows, p, gamma_points, alpha_points):
    gamma_nodes, quintile_id, alpha_nodes = create_type_grid(p, gamma_points, alpha_points)
    rows = []
    for idx, window in enumerate(windows):
        post = infer_gamma_posterior(window['training'], p, gamma_nodes, alpha_nodes)
        q_prob = np.array([post[quintile_id == q].sum() for q in range(1, 6)])
        q_hat = int(np.argmax(q_prob) + 1)
        rows.append(dict(h0=window['h0'], p1=window['p1'], p2=window['p2'],
                         cf1=window['cf1'], cf2=window['cf2'],
                         q=q_hat, confidence=float(q_prob[q_hat - 1]),
                         training_weeks=window['training_weeks'],
                         actual_h1=window['actual_h1'], actual_h2=window['actual_h2'],
                         gamma_posterior=post))
        if (idx + 1) % 1000 == 0:
            print(f'  Posterior classifications: {idx + 1:,} households', flush=True)
    return rows, gamma_nodes


# =============================================================================
# 5. DISCOUNT-ONLY TWO-PERIOD FIRM PROBLEM, WITH REAL BASELINE PRICES
# =============================================================================

def policy_objectives(sample, gamma_nodes, p, discounts):
    """Expected two-period dollar profit and logsum consumer surplus per HH.

    discounts = [d1_if_h0_outside, d1_if_h0_plain, d2_if_h1_outside,
                 d2_if_h1_plain]. Each discount applies to observed plain
    price in the respective calendar week, for every relevant household.
    """
    h0 = sample['h0']
    d1 = np.where(h0 == 'j', discounts[1], discounts[0])
    price1 = sample['p1'] * (1 - d1)
    price2_0 = sample['p2'] * (1 - discounts[2])
    price2_j = sample['p2'] * (1 - discounts[3])
    gamma = gamma_nodes[None, :]
    alpha = p['alpha_mean']
    beta = p['beta_binary']
    cf = p.get('price_control', 0.0)
    q0 = np.where(h0 == 'j', -1., 1.)[:, None]
    v1 = beta + gamma * q0 + alpha * price1[:, None] + cf * sample['cf1'][:, None]
    v2_j = beta - gamma + alpha * price2_j[:, None] + cf * sample['cf2'][:, None]
    v2_0 = beta + gamma + alpha * price2_0[:, None] + cf * sample['cf2'][:, None]
    share1 = expit(v1)
    share2j = expit(v2_j)
    share20 = expit(v2_0)
    # Marginal cost is supplied separately, and cannot be recovered from data.
    cost = sample['cost']
    r1 = (price1 - cost)[:, None] * share1
    r2j = (price2_j - cost)[:, None] * share2j
    r20 = (price2_0 - cost)[:, None] * share20
    exp_profit = r1 + share1 * r2j + (1. - share1) * r20
    # Logsum CS integrates over both actions in each period. Outside's
    # deterministic utility is zero, as in the original theory script.
    cs1 = np.logaddexp(0, v1) / (-alpha)
    cs2j = np.logaddexp(0, v2_j) / (-alpha)
    cs20 = np.logaddexp(0, v2_0) / (-alpha)
    exp_cs = cs1 + share1 * cs2j + (1. - share1) * cs20
    post = sample['post']
    return (np.sum(post * exp_profit, axis=1),
            np.sum(post * exp_cs, axis=1),
            np.sum(post * share1, axis=1))


def pack_group(rows, nodes, cost):
    if not rows:
        raise ValueError('Cannot pack empty group')
    return dict(h0=np.array([r['h0'] for r in rows]),
                p1=np.array([r['p1'] for r in rows], dtype=float),
                p2=np.array([r['p2'] for r in rows], dtype=float),
                cf1=np.array([r['cf1'] for r in rows], dtype=float),
                cf2=np.array([r['cf2'] for r in rows], dtype=float),
                cost=float(cost),
                post=np.vstack([r['gamma_posterior'] for r in rows]))


def optimize_discounts(sample, nodes, p, restarts=True):
    """Jointly maximize expected profit over four history-specific discounts.

    Joint optimization is necessary: when household prices/types are
    heterogeneous, changing d1 changes which households reach each terminal
    state, which in turn affects the optimal second-period discount.
    """
    def objective(d):
        profit, _, _ = policy_objectives(sample, nodes, p, d)
        return -float(profit.mean())
    initials = [np.zeros(4), np.full(4, .20)]
    if restarts:
        initials += [np.full(4, .60)]
    best = None
    for initial in initials:
        opt = minimize(objective, initial, method='L-BFGS-B',
                       bounds=[(0., 1.)] * 4,
                       options={'maxiter': 120, 'ftol': 1e-10})
        if best is None or opt.fun < best.fun:
            best = opt
    if best is None or not np.isfinite(best.fun):
        raise RuntimeError('Discount optimization failed.')
    return np.clip(best.x, 0, 1), bool(best.success), -float(best.fun)


# =============================================================================
# 6. AGGREGATE COUNTERFACTUAL OUTCOMES, NOT PERSON-LEVEL EXPORTS
# =============================================================================

def summarize(rows, nodes, p, common_d, targeted_d, cost):
    records = []
    for initial in ['0', 'j']:
        for quintile in range(1, 6):
            subset = [r for r in rows if r['h0'] == initial and r['q'] == quintile]
            if not subset:
                continue
            sample = pack_group(subset, nodes, cost)
            up, uc, us = policy_objectives(sample, nodes, p, common_d)
            ip, ic, iss = policy_objectives(sample, nodes, p, targeted_d[quintile])
            records.append(dict(initial_state=initial, quintile=f'Q{quintile}',
                                households=len(subset),
                                uniform_profit=float(up.mean()), targeted_profit=float(ip.mean()),
                                uniform_consumer_surplus=float(uc.mean()),
                                targeted_consumer_surplus=float(ic.mean()),
                                uniform_total_welfare=float((up + uc).mean()),
                                targeted_total_welfare=float((ip + ic).mean()),
                                uniform_predicted_plain_probability_t1=float(us.mean()),
                                targeted_predicted_plain_probability_t1=float(iss.mean()),
                                observed_plain_fraction_t1=float(np.mean([r['actual_h1'] == 'j' for r in subset]))))
    out = pd.DataFrame(records)
    for metric in ['profit', 'consumer_surplus', 'total_welfare']:
        den = out['uniform_' + metric].abs()
        out['pct_change_' + metric] = np.where(den > 1e-12,
             100 * (out['targeted_' + metric] - out['uniform_' + metric]) / den, np.nan)
    return out


def aggregate_summary(grouped):
    n = grouped['households'].to_numpy(float)
    summary = []
    for initial in ['ALL', 'j', '0']:
        table = grouped if initial == 'ALL' else grouped[grouped['initial_state'] == initial]
        weights = table['households'].to_numpy(float)
        for metric in ['profit', 'consumer_surplus', 'total_welfare']:
            u = np.average(table['uniform_' + metric], weights=weights)
            i = np.average(table['targeted_' + metric], weights=weights)
            summary.append(dict(initial_state=initial, outcome=metric,
                                households=int(weights.sum()),
                                common_value=float(u), targeted_value=float(i),
                                change_percent=float(100 * (i - u) / abs(u)) if abs(u) > 1e-12 else np.nan))
    return pd.DataFrame(summary)


# =============================================================================
# 7. MAIN RUNNER: READ, CLASSIFY, OPTIMIZE, SAVE
# =============================================================================

def main(argv=None, *, weekly_frame=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weekly-input', required=weekly_frame is None, type=Path)
    parser.add_argument('--estimates', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--min-training-weeks', type=int, default=6)
    parser.add_argument('--max-training-weeks', type=int, default=16)
    parser.add_argument('--gamma-points-per-quintile', type=int, default=5)
    parser.add_argument('--alpha-points', type=int, default=5)
    parser.add_argument('--max-households', type=int, default=None)
    parser.add_argument('--capacity', type=int, default=7)
    parser.add_argument('--cost', type=float, default=0.0)
    args = parser.parse_args(argv)
    require_server()
    require_data_path(args.estimates)
    require_data_path(args.output)
    if args.weekly_input is not None:
        require_data_path(args.weekly_input)
    if weekly_frame is not None and args.weekly_input is not None:
        parser.error('Supply one weekly input source.')
    if (args.min_training_weeks < 1 or args.max_training_weeks < args.min_training_weeks or
        args.gamma_points_per_quintile < 1 or args.alpha_points < 1 or args.cost < 0 or
        args.capacity < 1):
        parser.error('Check training, grid, cost, and capacity parameters.')
    args.output.mkdir(parents=True)
    print('=' * 78)
    print('REAL PURCHASE HISTORIES AND OBSERVED-PRICE DISCOUNT POLICIES')
    print('=' * 78, flush=True)
    p = load_estimates(args.estimates)
    if 'price_control' in p:
        print('Controlled specification: keeping fitted residual effects fixed.')
    else:
        print('Uncontrolled specification: no first-stage residual in utility.')
    weekly_input = args.weekly_input if weekly_frame is None else weekly_frame
    data = load_weeks(weekly_input, 'price_control' in p, args.capacity)
    del weekly_input, weekly_frame
    print(f'Loaded {len(data):,} real household-week rows', flush=True)
    windows, audit = create_household_windows(
        data, args.min_training_weeks, args.max_training_weeks, args.max_households)
    print(f'Eligible prepolicy/evaluation windows: {len(windows):,}', flush=True)
    print('Inferring pre-policy switching quintiles...', flush=True)
    rows, gamma_nodes = assign_quintiles(windows, p, args.gamma_points_per_quintile, args.alpha_points)
    # The windows carry the training data but are never written to disk.
    del windows
    print('Optimizing COMMON history-specific discounts...', flush=True)
    all_data = pack_group(rows, gamma_nodes, args.cost)
    common_d, common_ok, common_profit = optimize_discounts(all_data, gamma_nodes, p)
    print('COMMON discounts: ' + ', '.join(f'{x:.1%}' for x in common_d), flush=True)
    targeted_d = {}
    success = {'COMMON': common_ok}
    for q in range(1, 6):
        subset = [r for r in rows if r['q'] == q]
        if not subset:
            raise ValueError(f'No households classified as Q{q}; increase sample size or training window.')
        print(f'Optimizing TARGETED discounts Q{q}: {len(subset):,} households...', flush=True)
        sample = pack_group(subset, gamma_nodes, args.cost)
        d, ok, _ = optimize_discounts(sample, gamma_nodes, p)
        targeted_d[q] = d
        success[f'Q{q}'] = ok
    print('Computing counterfactual expected welfare by observed initial state...', flush=True)
    grouped = summarize(rows, gamma_nodes, p, common_d, targeted_d, args.cost)
    aggregate = aggregate_summary(grouped)
    group_path = args.output / 'welfare_by_group.csv'
    grouped.to_csv(group_path, index=False)
    aggregate.to_csv(args.output / 'aggregate_summary.csv', index=False)
    name = ['period1_if_initial_outside', 'period1_if_initial_plain',
            'period2_after_outside', 'period2_after_plain']
    discount_rows = []
    for regime, label, values in [('common', 'ALL', common_d)]:
        for key, value in zip(name, values):
            discount_rows.append(dict(regime=regime, quintile=label,
                                      decision=key, discount_fraction=float(value),
                                      discount_percent=100 * float(value)))
    for q in range(1, 6):
        for key, value in zip(name, targeted_d[q]):
            discount_rows.append(dict(regime='targeted', quintile=f'Q{q}',
                                      decision=key, discount_fraction=float(value),
                                      discount_percent=100 * float(value)))
    pd.DataFrame(discount_rows).to_csv(args.output / 'policy_discounts.csv', index=False)
    counts = pd.DataFrame([dict(h0=r['h0'], observed_h1=r['actual_h1'],
                                observed_h2=r['actual_h2']) for r in rows])
    (counts.groupby(['h0', 'observed_h1', 'observed_h2']).size().rename('households')
     .reset_index().to_csv(args.output / 'observed_paths.csv', index=False))
    by_q = pd.DataFrame([dict(quintile=f"Q{r['q']}", confidence=r['confidence'],
                               training_weeks=r['training_weeks']) for r in rows])
    (by_q.groupby('quintile').agg(households=('confidence', 'size'),
                                 mean_posterior_confidence=('confidence', 'mean'),
                                 mean_training_weeks=('training_weeks', 'mean'))
     .reset_index().to_csv(args.output / 'quintile_diagnostics.csv', index=False))
    lines = ['EMPIRICAL OBSERVED-PRICE DISCOUNT EXERCISE', '',
             f'weekly_input: {args.weekly_input}', f'estimates: {args.estimates}',
             f'households: {len(rows)}', f'observed_household_weeks_read: {len(data)}',
             f'alpha_mean: {p["alpha_mean"]:.8f}', f'beta_plain_binary: {p["beta_binary"]:.8f}',
             f'gamma_normal_mean: {p["mean_novelty"]:.8f}',
             f'gamma_normal_sd: {p["sd_novelty"]:.8f}',
             f'min_training_weeks: {args.min_training_weeks}',
             f'max_training_weeks: {args.max_training_weeks}',
             f'gamma_nodes_per_quintile: {args.gamma_points_per_quintile}',
             f'alpha_integration_nodes: {args.alpha_points}',
             f'cost: {args.cost}', 'delta: 1 (two equally weighted periods)',
             f'optimization_success: {success}', f'window_audit: {audit}',
             '', 'MODEL LIMITATIONS:',
             '- Price is an observed store/market menu proxy, not a verified transaction quote in zero-yogurt weeks.',
             '- Prepolicy quintiles are inferred from observed choices, not observed true types.',
             '- Counterfactual policy uses stylized binary gamma*q(history) rather than exact empirical novelty.',
             '- The price control, if used, is held fixed when hypothetical discounts are applied.',
             '- Marginal cost is assumed; observed retailer cost is not identified.',
             '- Predictions use one binary purchase occasion per theoretical period, not weekly package counts.',
             '- No equilibrium competitor-price or store response is modeled.',
             '- No future observed purchases are used to infer prepolicy type.',
             '- Existing observed choices are descriptive only; no future choice is held fixed under policy.',
             '- Prices cannot exceed observed price; discounts are percentages within [0,100].']
    (args.output / 'run_notes.txt').write_text('\n'.join(lines) + '\n')
    print('\nAGGREGATE RESULTS:')
    print(aggregate.to_string(index=False, float_format=lambda z: f'{z:.4f}'))
    print('\nFiles written to: ' + str(args.output), flush=True)


if __name__ == '__main__':
    main()
