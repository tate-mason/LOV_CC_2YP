"""Demonstrate the audit using synthetic prices only."""
import argparse
import ast
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from first_stage_audit import (
    FLAVORS, HISTORY, ROOT, audit_flavor, disjoint_donor_instrument,
    market_components, write_figures,
)


def reference_absorb():
    """Load the estimator's exact pure demeaning function without empirical dependencies."""
    path = ROOT / 'Code/final_simple/demand/estimation.py'
    tree = ast.parse(path.read_bytes())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'absorb_effects')
    namespace = {'np': np, 'pd': pd}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['absorb_effects']


def inputs():
    rng = np.random.default_rng(841)
    markets, exposures = [], []
    for week in pd.date_range('2020-01-04', periods=35, freq='7D'):
        week_level = rng.uniform(1., 1.6)
        for dma in range(1, 15):
            markets.append((week, dma, week_level + .07*dma + rng.uniform(0, 1.4)))
    markets = pd.DataFrame(markets, columns=['week', 'dma_cd', 'quote_dma_mean'])
    for week, cell in markets.groupby('week'):
        total = cell.quote_dma_mean.sum()
        for row in cell.itertuples():
            for k in range(3 + row.dma_cd % 4):
                exposures.append(dict(week=week, dma_cd=row.dma_cd, store_code_uc=row.dma_cd*10+k%2,
                    household_code=row.dma_cd*100+k,
                    price_plain=row.quote_dma_mean + .04*(k % 2) + rng.normal(0, .18),
                    iv_plain=(total-row.quote_dma_mean)/(len(cell)-1),
                    xi_other=rng.uniform(), xi_berry=rng.uniform(), xi_plain=rng.uniform()))
    return markets, pd.DataFrame(exposures)


class SyntheticAuditTests(unittest.TestCase):
    def test_balanced_exact_identity_and_store_wedge(self):
        markets, exposures = inputs()
        rows, _, fitted = audit_flavor('plain', exposures, markets, reference_absorb())
        by_stage = {(r['sample'], r['stage']): r for r in rows}
        for stage in ('week_fe', 'dma_week_fe'):
            row = by_stage['balanced_quote_universe', stage]
            self.assertAlmostEqual(row['slope'], -13, places=8)
            self.assertAlmostEqual(row['correlation'], -1., places=8)
        self.assertLess(abs(fitted['correlation']), 1.)
        self.assertTrue(np.isfinite(fitted['se_household']))
        self.assertTrue(np.isfinite(fitted['se_dma']))
        row = by_stage['exposure_decomposition', 'dma_week_fe_and_novelty']
        self.assertAlmostEqual(row['exclusion_covariance_share'], 1., places=9)
        self.assertLess(row['weekly_mean_residual_sd'], 1e-10)
        row = by_stage['quote_covered_decomposition', 'dma_week_fe_and_novelty']
        self.assertAlmostEqual(row['exposure_price_slope'],
                               row['quote_price_slope_component'] + row['store_menu_wedge_slope_component'])

    def test_missing_own_quote_and_changing_coverage(self):
        a, b = pd.to_datetime(['2020-01-04', '2020-01-11'])
        markets = pd.DataFrame([(a, 1, 2.), (a, 2, 4.), (b, 2, 3.),
                                (b, 3, 5.), (b, 4, 7.)],
                               columns=['week', 'dma_cd', 'quote_dma_mean'])
        exposures = pd.DataFrame([(a, 1, 4.), (b, 1, 5.), (b, 2, 6.)],
                                 columns=['week', 'dma_cd', 'iv'])
        rebuilt = market_components(markets, exposures)
        np.testing.assert_allclose(rebuilt.exclusion_term, [1., 0., 1.])
        np.testing.assert_allclose(rebuilt.weekly_mean, [3., 5., 5.])

    def test_fixed_donor_bundles_and_matched_sample(self):
        markets, exposures = inputs()
        donors = pd.DataFrame({'target_dma': [1, 2], 'donor_dma': [13, 14]})
        candidate = disjoint_donor_instrument(markets, donors)
        altered = disjoint_donor_instrument(
            markets.assign(quote_dma_mean=np.where(markets.dma_cd.isin([1, 2]),
                                                    1e3, markets.quote_dma_mean)), donors)
        pd.testing.assert_frame_equal(candidate, altered)
        rows, _, _ = audit_flavor('plain', exposures, markets, reference_absorb(), donors)
        by_stage = {(r['sample'], r['stage']): r for r in rows}
        group = 'dma_week_fe_and_novelty'
        self.assertEqual(by_stage['matched_original_iv', group]['observations'],
                         by_stage['disjoint_donor_iv', group]['observations'])
        self.assertGreater(by_stage['disjoint_donor_iv', group]['instrument_residual_sd'], 0)
        with self.assertRaisesRegex(ValueError, 'outside'):
            disjoint_donor_instrument(markets, donors.assign(donor_dma=[2, 14]))

    def test_disclosure_threshold(self):
        markets, exposures = inputs()
        _, panels, _ = audit_flavor('plain', exposures, markets, reference_absorb())
        for bins in panels.values():
            if not bins.empty:
                self.assertTrue((bins.rows >= 30).all())
                self.assertTrue((bins.cells >= 10).all())
        with tempfile.TemporaryDirectory() as output:
            write_figures({('plain', *key): value for key, value in panels.items()},
                          Path(output), 'Synthetic test only')
            self.assertEqual(len(list(Path(output).glob('*.pdf'))), 2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Optional directory for explicitly synthetic examples')
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(
        SyntheticAuditTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.output:
        args.output.mkdir(parents=True)
        markets, sample = inputs()
        datasets = sample.assign(price_berry=sample.price_plain, price_other=sample.price_plain,
                                 iv_berry=sample.iv_plain, iv_other=sample.iv_plain)
        rows, panels = [], {}
        for flavor in FLAVORS:
            estimates, bins, _ = audit_flavor(flavor, datasets, markets, reference_absorb())
            rows.extend(dict(source='synthetic', **estimate) for estimate in estimates)
            panels.update({(flavor, *key): value for key, value in bins.items()})
        pd.DataFrame(rows).to_csv(args.output/'synthetic_diagnostics.csv', index=False)
        write_figures(panels, args.output, 'Synthetic illustration only (no Nielsen observations)')
