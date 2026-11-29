"""Compare alternative calendar effects on the same first-stage sample."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from first_stage_audit import (
    FLAVORS, HISTORY, KEYS, cross_products, market_components, reconstruct,
    require_data_path, require_server, stage_statistics,
)


def comparison(frame, absorb):
    """Apply the same projection to the outcome, instrument and its two components."""
    values = frame[['price', 'iv', 'weekly_mean', 'exclusion_term', *HISTORY]].to_numpy(float)
    quarter = frame.week.dt.to_period('Q')
    # The estimator labels weeks by their Saturday. The first Saturday in
    # each quarter is slot 1, the second is slot 2, and so on.
    week_of_quarter = (frame.week - quarter.dt.start_time).dt.days // 7 + 1
    specifications = [
        ('weekly', [frame.week]),
        ('quarterly', [quarter]),
        ('quarterly_plus_week_of_quarter', [quarter, week_of_quarter]),
        ('yearly', [frame.week.dt.year]),
    ]
    for name, groups in specifications:
        absorbed = absorb(values, [*groups, frame.dma_cd])
        controls = absorbed[:, 4:]
        targets = absorbed[:, :4]
        residuals = targets - controls @ np.linalg.lstsq(controls, targets, rcond=None)[0]
        price, instrument, national, exclusion = residuals.T
        np.testing.assert_allclose(instrument, national + exclusion, atol=1e-9, rtol=1e-8)
        stats = stage_statistics(frame, residuals[:, :2])
        instrument_var = np.mean(instrument**2)
        covariance = np.mean(instrument * price)
        national_var = np.mean(national**2)
        exclusion_var = np.mean(exclusion**2)
        component_covariance = np.mean(national * exclusion)
        national_price_covariance = np.mean(national * price)
        exclusion_price_covariance = np.mean(exclusion * price)
        national_sd = np.sqrt(national_var)
        # The national term can have variation independent of the exclusion
        # term in a statistical sense. This does not establish exogeneity.
        national_net = national
        price_net = price
        if exclusion_var > 1e-20:
            national_net = national - exclusion * component_covariance / exclusion_var
            price_net = price - exclusion * exclusion_price_covariance / exclusion_var
        national_slope, national_corr, national_r2 = cross_products(price_net, national_net)
        if name == 'weekly' and national_sd > 1e-9:
            raise RuntimeError('Week fixed effects did not absorb the national weekly component.')
        yield dict(
            time_fe=name, time_fe_groups=groups[0].nunique(),
            week_of_quarter_fe_groups=groups[1].nunique() if len(groups) == 2 else 0, **stats,
            national_residual_sd=national_sd, exclusion_residual_sd=np.sqrt(exclusion_var),
            national_variance_share=national_var/instrument_var if instrument_var > 1e-20 else np.nan,
            exclusion_variance_share=exclusion_var/instrument_var if instrument_var > 1e-20 else np.nan,
            twice_component_covariance_share=(2*component_covariance/instrument_var
                                              if instrument_var > 1e-20 else np.nan),
            price_instrument_covariance=covariance,
            price_national_covariance=national_price_covariance,
            price_exclusion_covariance=exclusion_price_covariance,
            national_price_covariance_share=(national_price_covariance/covariance
                                             if abs(covariance) > 1e-16 else np.nan),
            exclusion_price_covariance_share=(exclusion_price_covariance/covariance
                                              if abs(covariance) > 1e-16 else np.nan),
            national_sd_net_of_exclusion=float(np.sqrt(np.mean(national_net**2))),
            national_slope_net_of_exclusion=national_slope,
            national_correlation_net_of_exclusion=national_corr,
            national_partial_R2_net_of_exclusion=national_r2,
        )


def run(args):
    require_server()
    for path in (args.fit_dir/'fit.json', args.fit_dir/'first_stage.csv', args.output):
        require_data_path(path)
    if args.output.exists():
        raise FileExistsError(f'Choose a new output directory: {args.output}')
    fit = json.loads((args.fit_dir/'fit.json').read_text())
    saved = dict(fit['settings'])
    if (fit.get('spec') != 'novelty_only' or fit.get('flavors') != ['other', 'berry', 'plain']
            or saved.get('no_price_control') is not False
            or saved.get('price_instrument') != 'within_flavor_equal_dma'):
        raise ValueError('Use a controlled three-flavor novelty-only fit with within-flavor equal-DMA prices.')
    for key in ('sample', 'panel', 'flavors'):
        saved[key] = Path(saved[key])
        require_data_path(saved[key])
    settings = SimpleNamespace(**dict(saved, output=args.output, products_extra=None,
        max_households=None, household_dma_column='dma_cd', habit_weight=0.))
    est, prepared, markets, _ = reconstruct(settings, fit)
    archived = pd.read_csv(args.fit_dir/'first_stage.csv').set_index('flavor')
    archived_time = 'quarterly' if saved.get('quarterly_first_stage_fe') else 'weekly'
    if saved.get('quarter_week_of_quarter_fe'):
        archived_time = 'quarterly_plus_week_of_quarter'
    rows = []
    for flavor in FLAVORS:
        print(f'Comparing time fixed effects for {flavor}', flush=True)
        price, iv = 'price_' + flavor, 'iv_' + flavor
        covered = np.isfinite(prepared[price]) & (prepared[price] > 0)
        sample = prepared.loc[covered, [*KEYS, 'household_code', *HISTORY, price, iv]].rename(
            columns={price: 'price', iv: 'iv'})
        sample = market_components(markets.loc[markets.flavor == flavor], sample)
        for result in comparison(sample, est.absorb_effects):
            if result['time_fe'] == archived_time:
                np.testing.assert_allclose(
                    [result[k] for k in ('slope', 'se_household', 'F_household', 'partial_R2', 'observations')],
                    archived.loc[flavor, ['iv_coefficient', 'iv_cluster_se', 'iv_cluster_F',
                                         'partial_R2', 'observations']].to_numpy(float),
                    rtol=1e-6, atol=1e-8)
            rows.append(dict(flavor=flavor, **result))
    result = pd.DataFrame(rows)
    args.output.mkdir(parents=True)
    result.to_csv(args.output/'first_stage_time_fe_comparison.csv', index=False, na_rep='undefined')
    columns = ['flavor', 'time_fe', 'slope', 'partial_R2', 'F_two_way_dma_week',
               'national_residual_sd', 'exclusion_residual_sd', 'price_national_covariance',
               'price_exclusion_covariance']
    print(result[columns].to_string(index=False), flush=True)
    print(f'Aggregate results written to {args.output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args())
