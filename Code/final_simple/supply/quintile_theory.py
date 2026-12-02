"""Pure normal-gamma theory: quintile-informed versus population-uniform pricing."""
from pathlib import Path
from statistics import NormalDist
import argparse
import json
import sys

import numpy as np
import pandas as pd

from pricing_model import expit, scalar_maximum
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'demand'))
from binary_welfare import evaluate_policy
from plot_supply_bins import plot_bins


def solve_distribution(gamma, weights, h0, alpha, beta, delta, price_floor=0.):
    """Fixed-belief terminal offers; persistent-type introductory objective.

    No posterior updating occurs after either outcome. Terminal offers maximize
    revenue under the unchanged input distribution. The introductory decision
    integrates each persistent type's probability times its continuation revenue.
    """
    g, mass = np.asarray(gamma, float), np.asarray(weights, float)
    if (g.ndim != 1 or mass.shape != g.shape or len(g) == 0
            or not np.isfinite(g).all() or not np.isfinite(mass).all()
            or (mass <= 0).any() or not np.isclose(mass.sum(), 1.)
            or h0 not in ['j', '0'] or alpha >= 0 or not 0 <= delta <= 1
            or not np.isfinite([alpha, beta, delta]).all()
            or (price_floor is not None and (not np.isfinite(price_floor) or price_floor < 0))):
        raise ValueError('Need finite types, positive normalized weights and valid pricing parameters.')
    price_scale = (30 + abs(beta) + np.max(abs(g))) / abs(alpha)
    second_price_floor = 0. if price_floor is None else price_floor
    price_scale = max(price_scale, second_price_floor + 1.)

    def purchase_probability(price, history):
        history_shift = -g if history == 'j' else g
        return expit(beta + alpha * price + history_shift)

    def best_second_price(history):
        def expected_revenue(price):
            # A dot product weights each type's share by its population mass.
            return price * float(mass @ purchase_probability(price, history))

        price, _ = scalar_maximum(expected_revenue, (second_price_floor, price_scale))
        return price

    price_after_yogurt = best_second_price('j')
    price_after_no_yogurt = best_second_price('0')
    revenue_after_yogurt = price_after_yogurt * purchase_probability(price_after_yogurt, 'j')
    revenue_after_no_yogurt = price_after_no_yogurt * purchase_probability(price_after_no_yogurt, '0')

    def first_price_objective(price):
        first_share = purchase_probability(price, h0)
        # Compute expected continuation for each persistent type before averaging.
        second_revenue = (
            first_share * revenue_after_yogurt
            + (1 - first_share) * revenue_after_no_yogurt
        )
        return float(mass @ (price * first_share + delta * second_revenue))

    lower = -price_scale if price_floor is None else price_floor
    wider_lower = -2 * price_scale if price_floor is None else price_floor
    first_price, value = scalar_maximum(first_price_objective, (lower, price_scale))
    # Repeat the search over a wider, denser grid as a numerical check.
    _, wide_value = scalar_maximum(first_price_objective, (wider_lower, 2 * price_scale), 321)
    np.testing.assert_allclose(value, wide_value, atol=1e-7)

    outcomes = evaluate_policy(
        g, h0, alpha, beta, delta, first_price, price_after_yogurt, price_after_no_yogurt,
    )
    reported_revenue = float(mass @ outcomes['revenue'])
    np.testing.assert_allclose(value, reported_revenue, rtol=1e-11, atol=1e-12)

    first_share = purchase_probability(first_price, h0)
    share_derivative = alpha * first_share * (1 - first_share)
    continuation_difference = revenue_after_yogurt - revenue_after_no_yogurt
    derivative = float(mass @ (
        first_share + share_derivative * (first_price + delta * continuation_difference)
    ))
    at_floor = price_floor is not None and abs(first_price - price_floor) < 1e-7
    # At the floor, only an increase in price is feasible.
    kkt_residual = max(derivative, 0.) if at_floor else abs(derivative)
    return dict(
        p1=first_price,
        p2j=price_after_yogurt,
        p20=price_after_no_yogurt,
        objective=value,
        reported_revenue=reported_revenue,
        first_order_residual=derivative,
        kkt_residual=kkt_residual,
        at_price_floor=at_floor,
    )


def run(output, mean=0., sd=1.25, nodes=21, beta=2., alpha=-1., delta=1.,
        exercise='pure theory; no estimated inputs', individual=True, price_floor=0.):
    if sd <= 0 or nodes < 2 or alpha >= 0 or not 0 <= delta <= 1:
        raise ValueError('Need positive SD, >=2 nodes, negative alpha and delta in [0,1].')
    x, w = np.polynomial.legendre.leggauss(nodes)
    probability = ((np.arange(5)[:, None]+(x+1)/2)/5).ravel()
    gamma = np.array([NormalDist(mean, sd).inv_cdf(float(p)) for p in probability])
    weights = np.tile(w/10, 5)
    labels = np.repeat([f'bin_{k+1}' for k in range(5)], nodes)
    for label in np.unique(labels):
        np.testing.assert_allclose(weights[labels == label].sum(), .2)

    rows = []
    diagnostics = []
    for h0 in ['j', '0']:
        common = solve_distribution(gamma, weights, h0, alpha, beta, delta, price_floor)
        diagnostics.append(dict(h0=h0, regime='common', group='population', **common))
        for group in dict.fromkeys(labels):
            mask = labels == group
            conditional = weights[mask]/weights[mask].sum()
            informed = solve_distribution(gamma[mask], conditional, h0, alpha, beta, delta, price_floor)
            diagnostics.append(dict(h0=h0, regime='informed', group=group, **informed))
            for regime, policy in [('informed', informed), ('common', common)]:
                outcomes = evaluate_policy(gamma[mask], h0, alpha, beta, delta,
                                           policy['p1'], policy['p2j'], policy['p20'])
                for k, g in enumerate(gamma[mask]):
                    rows.append(dict(scenario='Pure theory', h0=h0, regime=regime,
                        group=group, gamma=g, weight=weights[mask][k],
                        **{key:float(np.broadcast_to(value, (mask.sum(),))[k])
                           for key, value in outcomes.items()}))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output/'type_results.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(output/'solver_diagnostics.csv', index=False)
    plot_bins(results, output, individual=individual)
    (output/'settings.json').write_text(json.dumps(dict(
        exercise=exercise, mean_gamma=mean, sd_gamma=sd,
        beta=beta, alpha=alpha, delta=delta, bins=5, nodes_per_bin=nodes,
        bin_probability=.2, information='quintile known versus full-population uniform',
        beliefs='fixed within each observed bin or full population, in both histories',
        learning=False,
        price_floor=price_floor, subsidies_allowed=price_floor is None,
        introductory_objective='integral of type-specific purchase probability times continuation revenue',
        terminal_objective='static revenue under unchanged distribution; no history-based updating',
        evaluation='same persistent-type revenue as introductory objective',
        uniform_path='one population-weighted p1 to E[p2] per initial history',
        welfare='persistent gamma; policy-specific histories; zero marginal cost'), indent=2)+'\n')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mean', type=float, default=0.)
    parser.add_argument('--sd', type=float, default=1.25)
    parser.add_argument('--nodes', type=int, default=21)
    args = parser.parse_args()
    run(args.output, args.mean, args.sd, args.nodes)
