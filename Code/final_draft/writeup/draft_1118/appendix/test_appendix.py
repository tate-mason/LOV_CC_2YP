"""Independent numerical checks. The tests use in-memory synthetic fixtures."""
from math import isclose
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from appendix_exhibits import write_outputs
import robustness_pricing as robustness
from robustness_pricing import pricing


from theory_pricing import demand, direct_profit, solve


class TheoryDerivatives(unittest.TestCase):
    def test_finite_differences(self):
        step = 1e-5
        for beta, alpha, cost in ((2., -1., 0.), (1.3, -.7, .2)):
            for h0 in (-1, 1):
                for gamma in (-.7, -.2, 0., .35, .8):
                    with self.subTest(beta=beta, h0=h0, gamma=gamma):
                        center = solve(gamma, h0, beta, alpha, cost)
                        low = solve(gamma-step, h0, beta, alpha, cost)
                        high = solve(gamma+step, h0, beta, alpha, cost)
                        for solution in (low, center, high):
                            self.assertGreater(min(solution['price1'], solution['price2j'],
                                                   solution['price20']), 0.)
                        s, u, v = (center[key] for key in ('s', 'u', 'v'))
                        p1_prime = -(h0*s + (1-s)*(u+v)) / alpha
                        terminal_j_prime, terminal_0_prime = u/alpha, -v/alpha
                        expected = dict(price1=p1_prime, price2j=terminal_j_prime,
                                        price20=terminal_0_prime, difference=(u+v)/alpha,
                                        profit=(-h0*s+s*u-(1-s)*v)/alpha,
                                        profit_j=u/alpha, profit_0=-v/alpha)
                        for state, terminal_price_prime in (('j', terminal_j_prime),
                                                            ('0', terminal_0_prime)):
                            p2 = center['price2' + state]
                            expected['ratio_' + state] = (
                                p2*p1_prime-center['price1']*terminal_price_prime) / p2**2
                        for key, derivative in expected.items():
                            numerical = (high[key]-low[key]) / (2*step)
                            self.assertTrue(isclose(numerical, derivative, rel_tol=1e-7,
                                                    abs_tol=2e-8), (key, numerical, derivative))

    def test_boundary_is_constrained_optimum(self):
        gamma, h0, beta, alpha, cost = -5., 1, 2., -1., 0.
        solved = solve(gamma, h0, beta, alpha, cost)
        self.assertEqual(solved['price1'], 0.)
        for p in np.linspace(0, 20, 81):
            value = direct_profit(p, demand(p, h0, gamma, beta, alpha), cost,
                                  solved['profit_j'], solved['profit_0'])
            self.assertLessEqual(value, solved['profit'] + 1e-12)

    def test_fixed_belief_mixture_derivatives(self):
        gamma = np.array([-1., .5, 2.])
        weights = np.array([.2, .3, .5])
        alpha, beta, cost = -1.3, 1.1, .3

        def mixture(p, history):
            return np.dot(weights, [demand(p, history, g, beta, alpha) for g in gamma])

        def compare(function, p, history, continuation):
            shares = np.array([demand(p, history, g, beta, alpha) for g in gamma])
            analytic = mixture(p, history) + alpha * np.dot(weights, shares * (1-shares)) * (
                p-cost+continuation)
            numeric = (function(p+1e-5)-function(p-1e-5)) / 2e-5
            self.assertAlmostEqual(analytic, numeric, delta=2e-9)

        for history in (-1, 1):
            compare(lambda p: (p-cost)*mixture(p, history), 1.5, history, 0.)
            compare(lambda p: .7+(p-cost+.2)*mixture(p, history), 1.5, history, .2)


PARAMETERS = dict(inside_constant=1.4, beta_berry=.25, beta_plain=.6,
                  mu_log_minus_alpha=0., sd_log_minus_alpha=.2, mean_novelty=.15,
                  sd_novelty=1.2, alpha_mean=-np.exp(.02), price_control=.1)


def synthetic_weeks():
    records = []
    for household in range(8):
        for t, week in enumerate(pd.date_range('2020-01-04', periods=6, freq='7D')):
            row = dict(household_code=str(household), week=week)
            for index, flavor in enumerate(pricing.FLAVORS):
                row[flavor] = int((household+t+index) % 4 < 2)
                row['price_' + flavor] = 1.3 + .22*index + .07*t
                row['cf_' + flavor] = .01*(index-t)
                row['novelty_' + flavor] = .2*((household+t+index) % 5)
            records.append(row)
    return pricing.load_weeks(pd.DataFrame(records), True, 7)


class ObservedDiscountTests(unittest.TestCase):
    def test_focal_and_training(self):
        weekly = synthetic_weeks()
        weekly.loc[(weekly.household_code == '0') & (weekly.week == weekly.week.unique()[2]),
                   'price_other'] = np.nan
        default, counts = pricing.create_household_windows(weekly, 2, 2)
        self.assertEqual(counts['missing_plain_price'], 0)
        for focal in pricing.FLAVORS:
            windows = list(pricing.iter_household_windows(
                weekly, 2, 2, focal=focal, required_focals=pricing.FLAVORS))
            for window in windows:
                household = weekly[weekly.household_code == window['household']]
                start = 2 if window['household'] == '0' else 1
                self.assertEqual(window['training']['week'].max(), household.iloc[start].week)
                self.assertEqual(window['h0'], 'j' if household.iloc[start][focal] > 0 else '0')
                self.assertEqual(window['p1'], household.iloc[start+1]['price_' + focal])
                self.assertEqual(window['cf2'], household.iloc[start+2]['cf_' + focal])
        self.assertEqual(default[0]['p1'], weekly.iloc[2].price_plain)

    def test_calibration_and_quintile_grid(self):
        for focal, premium in (('plain', .6), ('berry', .25), ('other', 0.)):
            p = robustness.policy_parameters(PARAMETERS, robustness.Scenario(
                focal=focal, alpha='median', dispersion=1.5))
            self.assertAlmostEqual(p['beta_binary'], 1.4 + premium)
            self.assertAlmostEqual(p['alpha_mean'], -1.)
            self.assertAlmostEqual(p['sd_novelty'], 1.8)
        baseline_nodes, bins, _ = pricing.create_type_grid(PARAMETERS, 5, 5)
        full_nodes, full_bins, _ = pricing.create_type_grid(PARAMETERS, 5, 5, retained_mass=1.)
        np.testing.assert_array_equal(bins, np.repeat(np.arange(1, 6), 5))
        np.testing.assert_array_equal(bins, full_bins)
        self.assertLess(full_nodes[0], baseline_nodes[0])
        self.assertGreater(full_nodes[-1], baseline_nodes[-1])

    def test_welfare_and_fixed_firm_weights(self):
        window = dict(h0='0', p1=2., p2=3., cf1=0., cf2=0.)
        p = robustness.policy_parameters(PARAMETERS, robustness.BASELINE)
        grid = pricing.create_type_grid(p, 1, 1)
        rows = [dict(window, q=3, gamma_posterior=np.array([0., 0., 1., 0., 0.]))]
        sample = pricing.pack_group(rows, grid[0], 0.)
        d = np.array([.2, .2, .1, .3])
        profit, cs, probability = pricing.policy_objectives(sample, grid[0], p, d)
        alpha, beta, gamma = p['alpha_mean'], p['beta_binary'], grid[0][2]
        p1, p2j, p20 = 2.*.8, 3.*.7, 3.*.9
        sj, s0 = [demand(price, history, gamma, beta, alpha)
                  for price, history in ((p2j, -1), (p20, 1))]
        s1 = demand(p1, 1, gamma, beta, alpha)
        self.assertAlmostEqual(probability[0], s1)
        self.assertAlmostEqual(profit[0], direct_profit(p1, s1, 0., p2j*sj, p20*s0))
        self.assertAlmostEqual(cs[0], -(np.log1p(-s1) + s1*np.log1p(-sj)
                                      + (1-s1)*np.log1p(-s0))/(-alpha))

        case = robustness.Scenario(cap=.2)
        _, totals, offers = robustness.evaluate(rows, grid, p, case)
        alt_rows = [dict(rows[0], gamma_posterior=np.array([0., 0., .51, .49, 0.]))]
        _, alt_totals, alt_offers = robustness.evaluate(alt_rows, grid, p, case)
        self.assertEqual(offers, alt_offers)
        self.assertNotEqual(totals[0]['common_consumer_surplus'], alt_totals[0]['common_consumer_surplus'])
        for offer in offers:
            self.assertGreaterEqual(offer['objective']+1e-8, offer['no_discount_objective'])
            self.assertTrue(all(0 <= offer[key] <= case.cap for key in robustness.OFFER_NAMES))
        for regime in ('common', 'targeted'):
            row = totals[0]
            self.assertAlmostEqual(row[regime+'_total_welfare'],
                                   row[regime+'_consumer_surplus']+row[regime+'_profit'])

    def test_scenario_suite_and_figure_build(self):
        args = SimpleNamespace(gamma_points=1, alpha_points=1, min_training_weeks=2,
                               max_training_weeks=3, max_households=None, all=True)
        tables = robustness.run_scenarios(synthetic_weeks(), PARAMETERS,
                                         robustness.scenario_suite(), args)
        grouped, totals, offers, cutoffs, audit = tables
        self.assertEqual(audit['eligible_households'].nunique(), 1)
        self.assertEqual(set(totals['focal']), set(pricing.FLAVORS))
        self.assertEqual(set(cutoffs[cutoffs['name']=='trim_1']['percentile_low']),
                         {0., .2, .4, .6, .8})
        self.assertTrue((offers['objective'] + 1e-8 >= offers['no_discount_objective']).all())
        np.testing.assert_allclose(grouped['pct_change_profit'],
            100*grouped['dollar_change_profit']/grouped['common_profit'].abs())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_outputs(output, *tables, all_scenarios=True)
            for stem in ('alpha_sensitivity', 'gamma_dispersion', 'focal_category'):
                for suffix in ('csv', 'png', 'pdf'):
                    self.assertGreater((output / f'{stem}.{suffix}').stat().st_size, 0)
            self.assertIn(r'\label{tab:app-robust-cap}', (output/'appendix_exhibits.tex').read_text())


if __name__ == '__main__':
    unittest.main()
