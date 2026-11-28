"""First-stage identification diagnostics without fitting demand."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / 'Code/privacy'))
from server_data_policy import require_data_path, require_server

FLAVORS = ('plain', 'berry', 'other')
HISTORY = ['xi_other', 'xi_berry', 'xi_plain']
KEYS = ['week', 'dma_cd']


# 1. Recover the exact quote universe that supplies the existing instrument.
def reconstruct(settings, fit):
    sys.path.insert(0, str(ROOT / 'Code/final_simple/demand'))
    import estimation as est
    import polars as pl

    frame = est.prepare_data(settings)
    if len(frame) != fit['weeks'] or frame.household_code.nunique() != fit['households']:
        raise ValueError('Prepared sample totals differ from saved fit.')
    source = pl.scan_parquet(settings.sample)
    fields = source.collect_schema().names()
    source = source.filter(pl.col('panel_year').is_between(settings.first_year, settings.last_year))
    source = source.with_columns(est.normalized_upc_expr())
    if 'flavor' not in fields:
        products = est.DATA_DIR / 'RMS/combined/products_extra.parquet'
        require_data_path(products)
        flavor = est.read_flavors(settings.flavors, products)
        source = source.join(pl.from_pandas(flavor).lazy(), on='upc', how='left')
    price = 'price' if 'price' in fields else 'price_rms'
    quotes = (source.select('store_code_uc', 'upc', 'flavor',
                  pl.col(price).cast(pl.Float64).alias('price'),
                  pl.col(settings.household_dma_column).cast(pl.Float64).cast(pl.Int64).alias('dma_cd'),
                  pl.col('purchase_date').cast(pl.String).str.slice(0, 10).str.to_date().alias('date'))
              .filter(pl.col('price').is_finite() & (pl.col('price') > 0))
              .with_columns((pl.col('date') + pl.duration(
                  days=(6 - pl.col('date').dt.weekday()) % 7)).alias('week'))
              .drop('date').unique())
    markets = (quotes.group_by(['week', 'dma_cd', 'flavor'])
               .agg(pl.col('price').mean().alias('quote_dma_mean'), pl.len().alias('quotes'))
               .collect(engine='streaming').to_pandas())
    markets['week'] = pd.to_datetime(markets.week)
    quote_keys = ['week', 'store_code_uc', 'upc', 'flavor']
    shared = (quotes.group_by(quote_keys).agg(pl.col('dma_cd').n_unique().alias('n_dmas'))
              .group_by('flavor').agg(pl.len().alias('distinct_store_upc_week_quotes'),
                  (pl.col('n_dmas') > 1).sum().alias('quotes_shared_across_consumer_dmas'))
              .collect(engine='streaming').to_pandas())
    return est, frame, markets, shared.set_index('flavor')


# 2. Separate the national weekly mean from the arithmetic exclusion term.
def market_components(markets, exposures):
    stats = markets.groupby('week').quote_dma_mean.agg(weekly_mean='mean', covered_dmas='size')
    result = exposures.merge(markets[KEYS + ['quote_dma_mean']], on=KEYS, how='left',
                             validate='many_to_one')
    result = result.merge(stats, on='week', how='left', validate='many_to_one')
    own_covered = result.quote_dma_mean.notna()
    count = result.covered_dmas - 1
    if (own_covered & (count <= 0)).any():
        raise ValueError('Estimation included an instrument with no eligible donor.')
    result['exclusion_term'] = ((result.weekly_mean - result.quote_dma_mean)
                                / count.where(count > 0)).where(own_covered, 0.)
    result['rebuilt_iv'] = result.weekly_mean + result.exclusion_term
    if not np.isfinite(result[['iv', 'rebuilt_iv']].to_numpy()).all():
        raise ValueError('Nonfinite instrument on the fitted first-stage sample.')
    np.testing.assert_allclose(result.iv, result.rebuilt_iv, rtol=1e-10, atol=1e-10)
    return result


def balanced_donor_weeks(markets):
    donor_sets = markets.groupby('week').dma_cd.agg(lambda values: tuple(sorted(values)))
    if donor_sets.empty:
        return []
    # Use the most frequent exact donor set. A deterministic tie-break favors
    # larger sets and is independent of prices and first-stage coefficients.
    counts = donor_sets.value_counts()
    modal = max(counts.index, key=lambda group: (counts[group], len(group), group))
    return donor_sets.index[donor_sets.map(lambda group: group == modal)]


# 3. Regressions, fixed effects, and sandwich standard errors.
def centered(values):
    return values - values.mean(axis=0)


def residual_stages(values, frame, absorb, control_columns=()):
    if control_columns:
        combined = np.column_stack((values, frame[list(control_columns)].to_numpy(float)))
    else:
        combined = values
    yield 'raw', centered(values)
    yield 'week_fe', absorb(values, [frame.week])
    within = absorb(combined, [frame.week, frame.dma_cd])
    yield 'dma_week_fe', within[:, :values.shape[1]]
    if control_columns:
        controls = within[:, values.shape[1]:]
        targets = within[:, :values.shape[1]]
        yield 'dma_week_fe_and_novelty', targets - controls @ np.linalg.lstsq(
            controls, targets, rcond=None)[0]


def cross_products(y, z):
    zz, yy, zy = z @ z, y @ y, z @ y
    if zz <= 1e-20 or yy <= 1e-20:
        return np.nan, np.nan, np.nan
    correlation = zy / np.sqrt(zz * yy)
    return zy / zz, correlation, correlation**2


def cluster_variance(scores, denominator, keys):
    codes, levels = pd.factorize(keys, sort=False)
    groups = len(levels)
    if groups < 2:
        return np.nan, groups
    totals = np.bincount(codes, weights=scores)
    return float(totals @ totals / denominator**2 * groups / (groups - 1)), groups


def stage_statistics(frame, values):
    y, z = values[:, :2].T
    slope, corr, r2 = cross_products(y, z)
    result = dict(slope=slope, correlation=corr, partial_R2=r2, observations=len(frame),
                  dmas=frame.dma_cd.nunique(), weeks=frame.week.nunique(),
                  dma_week_cells=len(frame[KEYS].drop_duplicates()),
                  distinct_instrument_values=frame.iv.nunique(),
                  distinct_instrument_values_rounded_10=frame.iv.round(10).nunique(),
                  distinct_residualized_instrument_values_rounded_10=pd.Series(z.round(10)).nunique(),
                  instrument_residual_sd=float(z.std()), price_residual_sd=float(y.std()))
    if not np.isfinite(slope):
        return result
    scores = z * (y - slope*z)
    denominator = z @ z
    cell = pd.MultiIndex.from_frame(frame[KEYS])
    variances = {}
    clusters = {'dma': frame.dma_cd, 'week': frame.week, 'dma_week': cell}
    if 'household_code' in frame:
        clusters['household'] = frame.household_code
    for name, keys in clusters.items():
        variance, groups = cluster_variance(scores, denominator, keys)
        variances[name] = variance
        result[f'{name}_clusters'] = groups
    variances['two_way_dma_week'] = variances['dma'] + variances['week'] - variances['dma_week']
    for name, variance in variances.items():
        se = np.sqrt(variance) if variance >= 0 else np.nan
        result[f'se_{name}'] = se
        result[f'F_{name}'] = (slope / se)**2 if se > 0 else np.nan
    return result


def exposure_decomposition(frame, absorb):
    values = frame[['price', 'iv', 'weekly_mean', 'exclusion_term']].to_numpy(float)
    for stage, residuals in residual_stages(values, frame, absorb, HISTORY):
        y, z, national, term = residuals.T
        covariance = y @ z
        yield dict(sample='exposure_decomposition', stage=stage,
                   maximum_additive_identity_error=float(np.max(np.abs(z-national-term))),
                   weekly_mean_residual_sd=float(national.std()),
                   exclusion_term_residual_sd=float(term.std()),
                   instrument_residual_sd=float(z.std()),
                   exclusion_covariance_share=(y @ term) / covariance if abs(covariance) > 1e-16 else np.nan,
                   observations=len(frame))


def within_quote_coverage(frame, absorb):
    """Separate the association with own-DMA quote price from the menu wedge."""
    covered = frame[frame.quote_dma_mean.notna()]
    if covered.empty:
        return
    targets = np.column_stack((covered.price, covered.iv, covered.quote_dma_mean,
                               covered.price - covered.quote_dma_mean))
    for stage, residuals in residual_stages(targets, covered, absorb, HISTORY):
        y, z, quote, wedge = residuals.T
        denom = z @ z
        yield dict(sample='quote_covered_decomposition', stage=stage,
                   exposure_price_slope=(z @ y) / denom if denom > 1e-20 else np.nan,
                   quote_price_slope_component=(z @ quote) / denom if denom > 1e-20 else np.nan,
                   store_menu_wedge_slope_component=(z @ wedge) / denom if denom > 1e-20 else np.nan,
                   observations=len(covered))


# 4. Optional candidate uses fixed, external donor bundles provided by the user.
def disjoint_donor_instrument(markets, donor_map):
    keys = ['target_dma', 'donor_dma']
    donor_map = donor_map[keys].drop_duplicates()
    if donor_map.empty or donor_map.isna().any().any():
        raise ValueError('Donor map requires nonmissing target_dma and donor_dma values.')
    if set(donor_map.target_dma) & set(donor_map.donor_dma):
        raise ValueError('Donor DMAs must be outside the diagnostic target sample.')
    bundles = donor_map.groupby('target_dma').donor_dma.agg(lambda x: tuple(sorted(x)))
    if bundles.nunique() < 2:
        raise ValueError('Use at least two distinct fixed donor bundles to retain variation after week FE.')
    coverage = donor_map.groupby('target_dma').size().rename('required_donors')
    donors = markets.rename(columns={'dma_cd': 'donor_dma'})
    price = donors.merge(donor_map, on='donor_dma', how='inner')
    price = price.groupby(['week', 'target_dma']).quote_dma_mean.agg(
        alternative_iv='mean', observed_donors='size').reset_index()
    price = price.join(coverage, on='target_dma')
    return price.loc[price.observed_donors == price.required_donors,
                     ['week', 'target_dma', 'alternative_iv']].rename(columns={'target_dma': 'dma_cd'})


# 5. Compare the fitted first stage, price aggregation levels, and the exact identity.
def audit_flavor(flavor, frame, markets, absorb, donor_map=None):
    price = 'price_' + flavor
    iv = 'iv_' + flavor
    columns = ['household_code', 'store_code_uc', *KEYS, *HISTORY, price, iv]
    if 'zero_week_market_price' in frame:
        columns.append('zero_week_market_price')
    exposures = frame.loc[np.isfinite(frame[price]) & (frame[price] > 0), columns].rename(
        columns={price: 'price', iv: 'iv'})
    exposures = market_components(markets, exposures)
    dma_week = exposures.groupby(KEYS, sort=False).agg(
        price=('price', 'mean'), iv=('iv', 'first')).reset_index()
    direct = markets.rename(columns={'quote_dma_mean': 'price'}).copy()
    totals = direct.groupby('week').price.transform('sum')
    coverage = direct.groupby('week').price.transform('size')
    direct = direct.assign(iv=(totals-direct.price)/(coverage-1).where(coverage > 1))
    direct = direct[direct.iv.notna()]
    balanced_weeks = balanced_donor_weeks(markets)
    balanced = direct[direct.week.isin(balanced_weeks)]
    balanced_exposure = dma_week.merge(balanced[KEYS], on=KEYS, validate='one_to_one')
    data = [('balanced_dma_week_exposure_mean', balanced_exposure, ()),
            ('exposure', exposures, HISTORY), ('dma_week_exposure_mean', dma_week, ()),
            ('dma_week_quote_universe', direct, ()), ('balanced_quote_universe', balanced, ())]
    if 'zero_week_market_price' in exposures:
        direct_exposure = exposures[~exposures.zero_week_market_price]
        data.append(('exposure_excluding_any_market_price_fill', direct_exposure, HISTORY))
        unique_menu = (direct_exposure.groupby([*KEYS, 'store_code_uc'], sort=False)
                       .agg(price=('price', 'mean'), iv=('iv', 'first')).reset_index())
        data.append(('deduplicated_store_menu_exposure', unique_menu, ()))

    if donor_map is not None:
        alternative = disjoint_donor_instrument(markets, donor_map)
        matched = exposures.merge(alternative, on=KEYS, how='inner', validate='many_to_one')
        data.extend([('matched_original_iv', matched, HISTORY),
                     ('disjoint_donor_iv', matched.drop(columns='iv').rename(
                         columns={'alternative_iv': 'iv'}), HISTORY)])

    rows, panels = [], {}
    for label, sample, controls in data:
        if sample.empty:
            rows.append(dict(sample=label, stage='no_coverage', observations=0))
            continue
        values = sample[['price', 'iv']].to_numpy(float)
        for stage, residuals in residual_stages(values, sample, absorb, controls):
            result = dict(sample=label, stage=stage, **stage_statistics(sample, residuals))
            if label.startswith('balanced_') and stage != 'raw':
                result['balanced_implied_slope'] = -(balanced.dma_cd.nunique() - 1)
                result['slope_minus_balanced_implied'] = result['slope'] - result['balanced_implied_slope']
            rows.append(result)
            if label in ('exposure', 'dma_week_quote_universe'):
                displayed = values if stage == 'raw' else residuals
                panels[label, stage] = plot_bins(displayed[:, 1], displayed[:, 0], sample)
    rows.extend(exposure_decomposition(exposures, absorb))
    rows.extend(within_quote_coverage(exposures, absorb))
    markets_per_week = markets.groupby('week').dma_cd.nunique()
    rows.append(dict(sample='coverage', stage='raw', observations=len(exposures),
                     dmas=exposures.dma_cd.nunique(), weeks=exposures.week.nunique(),
                     dma_week_cells=len(dma_week),
                     max_within_dma_week_iv_range=float(
                         (exposures.groupby(KEYS).iv.max()-exposures.groupby(KEYS).iv.min()).max()),
                     distinct_instrument_values=exposures.iv.nunique(),
                     quote_dmas=markets.dma_cd.nunique(), quote_dma_week_cells=len(markets),
                     quote_weeks=markets.week.nunique(), minimum_quote_dmas_per_week=markets_per_week.min(),
                     median_quote_dmas_per_week=markets_per_week.median(),
                     maximum_quote_dmas_per_week=markets_per_week.max(),
                     exposures_without_own_quote_dma_week=int(exposures.quote_dma_mean.isna().sum()),
                     exposures_flagged_for_any_market_fill=int(exposures.zero_week_market_price.sum())
                     if 'zero_week_market_price' in exposures else np.nan,
                     modal_balanced_donor_weeks=len(balanced_weeks),
                     modal_balanced_donor_dmas=balanced.dma_cd.nunique(),
                     max_iv_reconstruction_error=(exposures.iv-exposures.rebuilt_iv).abs().max()))
    reported = next(r for r in rows if r['sample'] == 'exposure' and r['stage'] == 'dma_week_fe_and_novelty')
    return [dict(flavor=flavor, **r) for r in rows], panels, reported


# 6. Export only aggregate diagnostics and disclosure-screened bin averages.
def plot_bins(x, y, sample, min_rows=30, min_cells=10):
    edges = np.unique(np.quantile(x, np.linspace(0., 1., 21)))
    if len(edges) < 3:
        return pd.DataFrame(columns=['x', 'y'])
    bins = pd.Series(np.searchsorted(edges[1:-1], x, side='right'))
    frame = pd.DataFrame(dict(bin=bins, x=x, y=y, cell=pd.factorize(
        pd.MultiIndex.from_frame(sample[KEYS]), sort=False)[0]))
    by_bin = frame.groupby('bin').agg(x=('x', 'mean'), y=('y', 'mean'),
                                      rows=('x', 'size'), cells=('cell', 'nunique'))
    return by_bin.loc[(by_bin.rows >= min_rows) & (by_bin.cells >= min_cells)]


def write_figures(panels, output, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    stages = {'raw': 'Before fixed effects', 'week_fe': 'Week fixed effects removed',
              'dma_week_fe': 'DMA and week effects removed',
              'dma_week_fe_and_novelty': 'Effects and novelty removed'}
    for sample, stem, width in [('exposure', 'exposure_price_instrument', 4),
                                ('dma_week_quote_universe', 'dma_quote_price_instrument', 3)]:
        fig, axes = plt.subplots(3, width, figsize=(3.4*width, 8), layout='constrained')
        for i, flavor in enumerate(FLAVORS):
            for ax, (stage, title) in zip(axes[i], stages.items()):
                bin_means = panels.get((flavor, sample, stage), pd.DataFrame(columns=['x', 'y']))
                ax.scatter(bin_means.x, bin_means.y, color='#28556b', s=18)
                if bin_means.empty:
                    ax.text(.5, .5, 'Insufficient binned coverage', ha='center',
                            transform=ax.transAxes, fontsize=8)
                ax.set(title=title if i == 0 else '',
                       ylabel=flavor.title() if ax is axes[i, 0] else '')
                ax.tick_params(labelsize=8)
        fig.supxlabel('Instrument ($ per package; bin means)')
        fig.supylabel('Price ($ per package; bin means)')
        fig.suptitle(label)
        fig.savefig(output / f'{stem}.pdf')
        plt.close(fig)


def run_empirical(args):
    require_server()
    paths = [args.fit_dir/'fit.json', args.fit_dir/'first_stage.csv', args.output, args.donor_map]
    for path in paths:
        if path is not None:
            require_data_path(path)
    if args.output.exists():
        raise FileExistsError('Choose a new diagnostic output directory.')
    fit = json.loads((args.fit_dir/'fit.json').read_text())
    saved = dict(fit['settings'])
    if (fit.get('spec') != 'novelty_only' or fit.get('flavors') != ['other', 'berry', 'plain']
            or saved.get('no_price_control') is not False
            or saved.get('price_instrument') != 'within_flavor_equal_dma'):
        raise ValueError('Use the completed, within-flavor equal-DMA controlled novelty-only fit.')
    for key in ('sample', 'panel', 'flavors'):
        saved[key] = Path(saved[key])
        require_data_path(saved[key])
    settings = SimpleNamespace(**dict(saved, output=args.output, products_extra=None,
        max_households=None, household_dma_column='dma_cd', habit_weight=0.))
    est, frame, markets, shared = reconstruct(settings, fit)
    _, current = est.add_price_controls(frame)
    current = current.set_index('flavor')
    archived = pd.read_csv(args.fit_dir/'first_stage.csv').set_index('flavor')
    compare = ['iv_coefficient', 'iv_cluster_se', 'iv_cluster_F', 'partial_R2', 'observations']
    np.testing.assert_allclose(current.loc[list(FLAVORS), compare],
                               archived.loc[list(FLAVORS), compare], rtol=1e-6, atol=1e-8)
    donor_map = pd.read_csv(args.donor_map, dtype={'target_dma': int, 'donor_dma': int}) if args.donor_map else None
    records, panels = [], {}
    for flavor in FLAVORS:
        print(f'Auditing {flavor}', flush=True)
        rows, plots, fitted = audit_flavor(flavor, frame, markets.loc[markets.flavor == flavor],
                                          est.absorb_effects, donor_map)
        np.testing.assert_allclose([fitted[k] for k in
            ('slope', 'se_household', 'F_household', 'partial_R2', 'observations')],
            current.loc[flavor, compare].to_numpy(float), rtol=1e-6, atol=1e-8)
        rows.append(dict(flavor=flavor, sample='shared_quote_coverage', stage='raw',
                         **shared.loc[flavor].to_dict()))
        records.extend(rows)
        panels.update({(flavor, *key): value for key, value in plots.items()})
    args.output.mkdir(parents=True)
    pd.DataFrame(records).to_csv(args.output/'first_stage_diagnostics.csv', index=False)
    write_figures(panels, args.output, 'Saved within-flavor first-stage fit')
    print(f'Aggregate diagnostics written to {args.output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--donor-map', type=Path,
                        help='Optional server CSV with preselected target_dma and donor_dma columns.')
    run_empirical(parser.parse_args())
