"""Pure MNL kernels: yogurt-category switching, flavor tastes, no habit.

No empirical I/O. An observation is one shopping week, including no yogurt.
Types persist across each household's whole history. Other is the reference flavor.
"""
import numpy as np

PARAMETERS = ['inside_constant', 'beta_berry', 'beta_plain',
              'mu_log_minus_alpha', 'sd_log_minus_alpha', 'mean_novelty', 'sd_novelty']
FLAVORS = ['other', 'berry', 'plain']


def logsumexp(x, axis=None, keepdims=False):
    maximum = np.max(x, axis=axis, keepdims=True)
    result = maximum+np.log(np.exp(x-maximum).sum(axis=axis, keepdims=True))
    return result if keepdims else np.squeeze(result, axis=axis)


def draws(number, seed):
    if number < 2 or number % 2:
        raise ValueError('Need an even integration draw count >=2.')
    half = np.random.default_rng(seed).standard_normal((number//2, 2))
    return np.vstack([half, -half])


def objective(theta, data, integration, household=False):
    """Mean negative household log likelihood and analytic score.

    One Bernoulli outcome per observed shopping week: any yogurt or no yogurt.
    Flavor utilities enter only through their inclusive value. Neither package
    quantity nor which flavor was purchased defines the binary outcome or history.
    """
    (
        inside_constant, berry, plain,
        mean_log_price_sensitivity, sd_log_price_sensitivity,
        mean_gamma, sd_gamma,
    ) = theta
    beta = inside_constant + np.array([0., berry, plain])
    household_ids, household_count = data['hh'], data['n_households']
    history_weight = data['history_sign']
    purchase = data['purchase']
    log_likelihood_by_draw = []
    score_by_draw = []

    for price_draw, gamma_draw in integration:
        alpha = -np.exp(mean_log_price_sensitivity + sd_log_price_sensitivity * price_draw)
        gamma = mean_gamma + sd_gamma * gamma_draw
        # Utility is a matrix with one row per week and one column per flavor.
        # [:, None] gives each week's history weight to all three flavors.
        utility = beta + alpha * data['prices'] + gamma * history_weight[:, None]
        utility = np.where(data['available'], utility, -np.inf)
        all_utility = np.column_stack([utility, np.zeros(len(household_ids))])
        all_choice_logsum = logsumexp(all_utility, axis=1, keepdims=True)
        log_probability = all_utility - all_choice_logsum

        # Adding up the three yogurt probabilities gives the binary event.
        yogurt_logsum = logsumexp(utility, axis=1, keepdims=True)
        log_yogurt_probability = yogurt_logsum[:, 0] - all_choice_logsum[:, 0]
        log_outside_probability = log_probability[:, 3]
        weekly_log_likelihood = (
            purchase * log_yogurt_probability + (1 - purchase) * log_outside_probability
        )
        # Weighted bincount adds each week's contribution to its household.
        log_likelihood_by_draw.append(np.bincount(household_ids, weights=weekly_log_likelihood, minlength=household_count))
        flavor_given_yogurt = np.exp(utility-yogurt_logsum)
        # The derivative compares the flavor shares conditional on the
        # observed yogurt event with the model's unconditional flavor shares.
        flavor_share = np.exp(log_probability[:, :3])
        flavor_score = purchase[:, None] * flavor_given_yogurt - flavor_share
        intercept_score = flavor_score.sum(axis=1)
        price_score = alpha*(flavor_score*data['prices']).sum(axis=1)
        gamma_score = history_weight*intercept_score
        scores = [intercept_score, flavor_score[:, 1], flavor_score[:, 2],
                  price_score, price_score*price_draw, gamma_score, gamma_score*gamma_draw]
        score_by_draw.append(np.column_stack([
            np.bincount(household_ids, weights=score, minlength=household_count) for score in scores]))
    # A type persists across weeks. Sum weeks within household first,
    # then integrate over the draw axis for each household.
    log_likelihood_by_draw = np.asarray(log_likelihood_by_draw)
    household_logsum = logsumexp(log_likelihood_by_draw, axis=0)
    draw_weights = np.exp(log_likelihood_by_draw-household_logsum)
    # Add a parameter axis to apply the same draw weight to every score.
    score = (draw_weights[:, :, None] * np.asarray(score_by_draw)).sum(axis=0)
    household_log_likelihood = household_logsum-np.log(len(integration))
    if household:
        return household_log_likelihood, score
    # SciPy minimizes, so return the negative mean and its derivative.
    return -float(household_log_likelihood.mean()), -score.mean(axis=0)


def pooled_prediction(theta, data, integration, return_participation=False):
    """Aggregate fit checks only; caller aggregates before persisting anything."""
    (
        inside_constant, berry, plain,
        mean_log_price_sensitivity, sd_log_price_sensitivity,
        mean_gamma, sd_gamma,
    ) = theta
    beta = inside_constant + np.array([0., berry, plain])
    probability = np.zeros((len(data['hh']), 4))
    participation = np.zeros(len(data['hh']))
    for price_draw, gamma_draw in integration:
        utility = beta-np.exp(mean_log_price_sensitivity + sd_log_price_sensitivity * price_draw)*data['prices']
        utility += (mean_gamma + sd_gamma * gamma_draw)*data['history_sign'][:, None]
        utility = np.where(data['available'], utility, -np.inf)
        utility = np.column_stack([utility, np.zeros(len(utility))])
        probability_for_draw = np.exp(utility-logsumexp(utility, axis=1, keepdims=True))
        probability += probability_for_draw/len(integration)
        participation += probability_for_draw[:,:3].sum(axis=1)/len(integration)
    return (probability, participation) if return_participation else probability
