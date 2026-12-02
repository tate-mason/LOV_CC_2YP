"""Synthetic validation. These fixtures contain no research data."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import sys

import numpy as np
import pandas as pd

from empirical_simulated_discount_pricing import (
    ROOT, DECISIONS, Demand, build_trimmed_empirical_population, build_price_environments,
    collect_store_week_prices, evaluate_policy, optimize_price, run_exercise, share,
    solve_policy, surplus, welfare_summary,
)
from simulated_discount_outputs import price_summary, write_results

sys.path.insert(0, str(ROOT / 'dumbed_down_code'))
import empirical_pricing_plain_vs_all as original


SYNTHETIC_DEMAND = Demand(beta=-1.25, alpha=-3.5, gamma_mean=-.84, gamma_sd=2.1)


def synthetic_menus():
    frame = pd.DataFrame([
        ('2020-01-04', 'A', 2., False),
        ('2020-01-04', 'A', 2., False),
        ('2020-01-11', 'A', 2.3, False),
        ('2020-01-18', 'A', 2.1, False),
        ('2020-01-04', 'B', 2., False),
        ('2020-01-11', 'B', 2.3, False),
        ('2020-01-18', 'B', -2., False),
        ('2020-01-25', 'B', 3., True),
        ('2020-01-25', 'C', np.inf, False),
        ('2020-02-01', 'D', np.nan, False),
    ], columns=['week', 'store_code_uc', 'price_plain', 'zero_week_market_price'])
    return collect_store_week_prices([frame.iloc[:1], frame.iloc[1:]])


class SyntheticPricingTests(unittest.TestCase):
    def test_a_reproduce_original_population_and_unrestricted_policy(self):
        demand = SYNTHETIC_DEMAND
        gamma, groups, weights = build_trimmed_empirical_population(demand, 25)
        population = original.build_trimmed_empirical_population(demand.gamma_mean, demand.gamma_sd, 25)
        np.testing.assert_allclose(gamma, [row['gamma'] for row in population], atol=1e-13)
        np.testing.assert_array_equal(groups, [row['quintile'] for row in population])
        np.testing.assert_array_equal(weights, [row['weight'] for row in population])
        for group in (None, 1, 2, 3, 4, 5):
            members = np.ones(len(gamma), dtype=bool) if group is None else groups == group
            originals = [row for row, selected in zip(population, members) if selected]
            policy = solve_policy(gamma[members], weights[members], demand, 4., 4., 1., 1e-9, 801)
            old_p2 = [original.solve_period2_price(h, originals, demand.beta, demand.alpha)[0]
                      for h in ('j', '0')]
            old_p1 = [original.solve_period1_price(h, originals, *old_p2, demand.beta, demand.alpha)[0]
                      for h in ('j', '0')]
            for decision, old_price in zip(DECISIONS, old_p1 + old_p2):
                new_price, _, diag = policy[decision]
                self.assertGreater(new_price, 0)
                self.assertLess(new_price, 4)
                self.assertAlmostEqual(old_price, new_price, delta=.005)
                self.assertLessEqual(diag['price_distance_from_grid'], .005)
                self.assertLessEqual(diag['refined_minus_grid'], 1e-5)
            outcomes = evaluate_policy(gamma[members], weights[members], demand, '0', policy)
            exact = original.evaluate_policy_on_group(
                originals, '0', *(policy[d][0] for d in (DECISIONS[1], *DECISIONS[2:])),
                demand.beta, demand.alpha)
            for metric in exact:
                self.assertAlmostEqual(outcomes[metric], exact[metric])

    def test_b_discount_constraints_and_grid_agreement(self):
        gamma, _, weight = build_trimmed_empirical_population(SYNTHETIC_DEMAND, 8)
        for cap in (0., .2, .4, 1.):
            for decision, (price, discount, diag) in solve_policy(
                    gamma, weight, SYNTHETIC_DEMAND, 1.2, .85, cap, 1e-9, 1201).items():
                base = 1.2 if decision in DECISIONS[:2] else .85
                self.assertTrue(0 <= price <= base)
                self.assertTrue(0 <= discount <= cap + 1e-12)
                self.assertAlmostEqual(price, base*(1-discount))
                self.assertLessEqual(diag['price_distance_from_grid'], diag['grid_step'] + 1e-9)
                self.assertLessEqual(diag['refined_minus_grid'], 1e-5)

    def test_c_stable_probabilities_and_logsum(self):
        gamma = np.array([-1e5, 0., 1e5])
        for history in ('j', '0'):
            p = share(2., history, gamma, SYNTHETIC_DEMAND)
            self.assertTrue(np.all((p >= 0.) & (p <= 1.)))
            self.assertTrue(np.isfinite(surplus(2., history, gamma, SYNTHETIC_DEMAND)).all())

    def test_d_homogeneous_population_gives_same_policy_and_outcomes(self):
        menus, _ = synthetic_menus()
        _, environments, _ = build_price_environments(menus)
        demand = Demand(-1.25, -3.5, -.84, 0.)
        policy, welfare, _ = run_exercise(environments, demand, 3, 1., 1e-9, 401)
        for _, group in policy.groupby(['environment_id', 'decision']):
            np.testing.assert_allclose(group.price, group.price.iloc[0], atol=1e-7)
        aggregate = welfare_summary(welfare, [])
        np.testing.assert_allclose(aggregate.filter(like='dollar_change'), 0., atol=1e-8)

    def test_e_targeting_weakly_improves_aggregate_profit_in_synthetic_benchmark(self):
        menus, _ = synthetic_menus()
        _, environments, _ = build_price_environments(menus)
        _, welfare, _ = run_exercise(environments, SYNTHETIC_DEMAND, 10, 1., 1e-8, 501)
        self.assertGreaterEqual(welfare_summary(welfare, []).dollar_change_profit.iloc[0], -1e-10)

    def test_f_baseline_changes_feasible_problem(self):
        gamma, _, weight = build_trimmed_empirical_population(SYNTHETIC_DEMAND, 10)
        low = solve_policy(gamma, weight, SYNTHETIC_DEMAND, .01, .02, 1., 1e-10, 401)
        high = solve_policy(gamma, weight, SYNTHETIC_DEMAND, 3., 3., 1., 1e-10, 401)
        self.assertEqual(low[DECISIONS[2]][0], .02)
        self.assertGreater(high[DECISIONS[2]][0], .02)

    def test_g_pairs_weights_and_repeated_runs(self):
        menus, counts = synthetic_menus()
        self.assertEqual(counts['valid_unique_store_weeks'], 5)
        self.assertEqual(counts['invalid_price_rows'], 3)
        self.assertEqual(counts['market_fallback_rows_excluded'], 1)
        exact, environments, method = build_price_environments(menus)
        self.assertEqual(method, 'consecutive_store_weeks')
        np.testing.assert_array_equal(exact.source_pairs, [2, 1])
        np.testing.assert_allclose(environments.weight, [2/3, 1/3])
        _, limited, _ = build_price_environments(menus, 1)
        self.assertEqual(limited.weight.iloc[0], 1.)
        self.assertEqual(limited.represented_pairs.iloc[0], 3)
        args = (environments, SYNTHETIC_DEMAND, 5, 1., 1e-8, 401)
        for first, second in zip(run_exercise(*args), run_exercise(*args)):
            pd.testing.assert_frame_equal(first, second, check_exact=True)

    def test_source_fallback_and_conflicting_quotes(self):
        menus, _ = synthetic_menus()
        no_pairs = menus.iloc[[0, 2]]
        with self.assertRaisesRegex(ValueError, 'No consecutive'):
            build_price_environments(no_pairs)
        _, pairs, method = build_price_environments(no_pairs, allow_same_price_fallback=True)
        self.assertEqual(method, 'same_observed_price_both_periods')
        np.testing.assert_array_equal(pairs.baseline_period1, pairs.baseline_period2)
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            collect_store_week_prices([menus, menus.iloc[:1].assign(price_plain=20.)])

    def test_compare_optimizer_to_dense_grid_for_multiple_peaks(self):
        def two_peaks(price):
            return np.exp(-500*(price-.29)**2) + 1.5*np.exp(-500*(price-.84)**2)

        price, _, _ = optimize_price(1., 1., -1., 1e-9, 1001, two_peaks)
        self.assertAlmostEqual(price, .84, delta=1e-6)

    def test_synthetic_report_writes_all_deliverables(self):
        menus, counts = synthetic_menus()
        exact, environments, method = build_price_environments(menus)
        policy, welfare, diagnostics = run_exercise(environments, SYNTHETIC_DEMAND, 3, 1., 1e-8, 201)
        pooled = price_summary([2., 4.], [2, 1], 'synthetic')
        self.assertEqual(pooled['observations'], 3)
        self.assertEqual(pooled['median'], 2.)
        csv_names = ('baseline_price_summary', 'optimal_discounts_by_quintile', 'optimal_offered_prices',
                     'welfare_by_quintile', 'welfare_by_initial_state', 'aggregate_welfare')
        server_csv_names = ('price_environment_diagnostics', 'optimal_discounts_by_environment',
                            'optimal_offered_prices_by_environment', 'optimization_diagnostics')
        pdf_names = ('observed_baseline_price_distribution', 'optimal_discounts',
                     'optimal_offered_prices', 'welfare_percentage_changes', 'welfare_dollar_changes')
        with tempfile.TemporaryDirectory(prefix='synthetic-discount-test-') as directory:
            output = Path(directory)
            write_results(output, menus, counts, exact, environments, method, policy, welfare,
                          diagnostics, SYNTHETIC_DEMAND, True, SimpleNamespace(synthetic_test=True))
            for suffix, names in [('csv', csv_names), ('pdf', pdf_names)]:
                for name in names:
                    self.assertGreater((output / f'{name}.{suffix}').stat().st_size, 0)
            for name in server_csv_names:
                self.assertGreater((output / 'server_only' / f'{name}.csv').stat().st_size, 0)
                self.assertFalse((output / f'{name}.csv').exists())
            for name, reported, original in (
                ('optimal_offered_prices', 'offered_price', 'price'),
                ('optimal_discounts_by_quintile', 'discount_percent', 'discount_percent'),
            ):
                summary = pd.read_csv(output / f'{name}.csv')
                groups = ['regime', 'quintile', 'decision']
                self.assertEqual(list(summary.columns), groups + [reported])
                self.assertEqual(len(summary), 24)
                for key, decisions in policy.groupby(groups):
                    value = summary.set_index(groups).loc[key, reported]
                    self.assertAlmostEqual(value, np.average(
                        decisions[original], weights=decisions.environment_weight,
                    ))


if __name__ == '__main__':
    unittest.main()
