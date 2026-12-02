"""Pure category-switching pricing with explicit common/separate flavor prices."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'demand'))
from category_switching import logsumexp
from quintile_theory import solve_distribution


def probabilities(prices, gamma, h0, alpha, beta):
    """Return choice probabilities along the last axis in flavor order, then outside."""
    gamma = np.asarray(gamma)
    history_shift = -gamma if h0 == 'j' else gamma
    flavor_utility = np.asarray(beta) + alpha * np.asarray(prices) + history_shift[..., None]
    outside_utility = np.zeros((*flavor_utility.shape[:-1], 1))
    utility = np.concatenate([flavor_utility, outside_utility], axis=-1)
    return np.exp(utility - logsumexp(utility, axis=-1, keepdims=True))


def outcomes(gamma, h0, alpha, beta, delta, p1, p2j, p20):
    """Evaluate a price plan for each gamma type.

    p1 is the first-week price vector. p2j applies after yogurt and p20
    applies after no yogurt. The initial history h0 is either 'j' or '0'.
    """
    gamma = np.asarray(gamma)
    first_flavor_shares = probabilities(p1, gamma, h0, alpha, beta)[..., :3]
    shares_after_yogurt = probabilities(p2j, gamma, 'j', alpha, beta)[..., :3]
    shares_after_no_yogurt = probabilities(p20, gamma, '0', alpha, beta)[..., :3]
    first_yogurt_share = first_flavor_shares.sum(axis=-1)
    first_outside_share = 1 - first_yogurt_share

    # The dot product sums price times purchase probability over flavors.
    first_revenue = first_flavor_shares @ np.asarray(p1)
    revenue_after_yogurt = shares_after_yogurt @ np.asarray(p2j)
    revenue_after_no_yogurt = shares_after_no_yogurt @ np.asarray(p20)
    second_revenue = (
        first_yogurt_share * revenue_after_yogurt
        + first_outside_share * revenue_after_no_yogurt
    )
    revenue = first_revenue + delta * second_revenue

    def surplus(prices, history):
        # Welfare uses utility levels, including the history-dependent outside option.
        base_utility = np.asarray(beta) + alpha * np.asarray(prices)
        flavor_utility = np.broadcast_to(base_utility, (*gamma.shape, 3)).copy()
        if history == '0':
            flavor_utility += gamma[..., None]
        outside_utility = gamma if history == 'j' else np.zeros_like(gamma)
        utility = np.concatenate([flavor_utility, outside_utility[..., None]], axis=-1)
        return logsumexp(utility, axis=-1) / (-alpha)

    first_surplus = surplus(p1, h0)
    second_surplus = (
        first_yogurt_share * surplus(p2j, 'j')
        + first_outside_share * surplus(p20, '0')
    )
    consumer_surplus = first_surplus + delta * second_surplus
    second_yogurt_share = (
        first_yogurt_share * shares_after_yogurt.sum(axis=-1)
        + first_outside_share * shares_after_no_yogurt.sum(axis=-1)
    )
    return dict(
        revenue=revenue,
        consumer_surplus=consumer_surplus,
        total_welfare=consumer_surplus + revenue,
        revenue1=first_revenue,
        revenue2=second_revenue,
        consumer_surplus1=first_surplus,
        consumer_surplus2=second_surplus,
        quantity1=first_yogurt_share,
        purchase_week1=first_yogurt_share,
        quantity2=second_yogurt_share,
    )


def solve(gamma, weights, h0, alpha, beta, delta=1., mode='common_price', price_floor=0.):
    """Exact common-markup reduction, with separate-price FOC certification.

    One owner, common fixed alpha, equal zero costs, and category-only transitions
    imply equal prices across flavors even when three independent prices are
    permitted. For any inclusive value, a common price maximizes conditional
    revenue (the difference is a KL divergence). Thus the scalar reduction is
    also the global solution of the unrestricted three-price problem.
    """
    if mode not in ['common_price', 'separate_flavor_prices']:
        raise ValueError('Unknown pricing mode.')
    beta = np.asarray(beta, float)
    if beta.shape != (3,) or not np.isfinite(beta).all():
        raise ValueError('Need three finite flavor intercepts.')
    gamma = np.asarray(gamma, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (gamma.ndim != 1 or gamma.shape != weights.shape or not len(gamma)
            or not np.isfinite(gamma).all() or not np.isfinite(weights).all()
            or (weights <= 0).any() or not np.isclose(weights.sum(), 1)
            or alpha >= 0 or not np.isfinite(alpha) or h0 not in ['j', '0']
            or not 0 <= delta <= 1):
        raise ValueError('Invalid pricing distribution or parameters.')
    # The log-sum of the flavor intercepts is the intercept when all
    # flavors have the same price. Solve that one-price problem first.
    effective_beta = float(logsumexp(beta))
    result = solve_distribution(gamma, weights, h0, alpha, effective_beta, delta, price_floor)
    for key in ['p1', 'p2j', 'p20']:
        result[key] = np.full(3, result[key])
    first_prices = result['p1']
    second_prices = result['p2j'], result['p20']
    full = outcomes(gamma, h0, alpha, beta, delta, first_prices, *second_prices)
    expected_revenue = weights @ full['revenue']
    np.testing.assert_allclose(result['objective'], expected_revenue, atol=1e-10)
    # All three unconstrained first-price derivatives must vanish, not just
    # their sum along a common-price direction.
    epsilon = 1e-5
    derivatives = []
    for flavor_index in range(3):
        bump = np.zeros(3)
        bump[flavor_index] = epsilon
        plus = outcomes(gamma, h0, alpha, beta, delta, first_prices + bump, *second_prices)
        minus = outcomes(gamma, h0, alpha, beta, delta, first_prices - bump, *second_prices)
        revenue_change = weights @ (plus['revenue'] - minus['revenue'])
        derivatives.append(float(revenue_change) / (2 * epsilon))
    gradients = np.asarray(derivatives)
    lower_bound = price_floor if price_floor is not None else -np.inf
    at_bound = first_prices <= lower_bound + 1e-7
    # At the bound only a price increase is feasible, so only a positive
    # derivative indicates room to improve.
    residuals = np.where(at_bound, np.maximum(gradients, 0.), np.abs(gradients))
    result['flavor_first_order_residual'] = float(residuals.max())
    result['flavor_first_derivatives'] = gradients
    result['mode'] = mode
    result['effective_beta'] = effective_beta
    return result
