"""Estimation. Fit weekly category choice with persistent random coefficients."""

from pathlib import Path
import sys

# The research server policy is shared with the main project.
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "Code/privacy"))
from server_data_policy import require_server, require_data_path, server_only
from contextlib import contextmanager
import json
import multiprocessing as mp
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize

from summary import normalized_upc_expr


# === 1. Recover observed weeks, including weeks with no yogurt === #


def flag_yogurt_lines(source, known_yogurt_upcs=None):
    """Retail-known yogurt UPCs supplement HMS module classifications.

    The original match selects RMS modules, not HMS modules. HMS metadata alone
    therefore cannot define the pre-match yogurt total used for reconciliation.
    """
    text = pl.col("upc").cast(pl.String).str.strip_chars()
    canonical = text.str.replace(r"\.0+$", "").str.strip_chars_start("0")
    source = source.with_columns(
        pl.when(text.str.contains(r"^[0-9]+(?:\.0+)?$"))
        .then(pl.when(canonical == "").then(pl.lit("0")).otherwise(canonical))
        .otherwise(text)
        .alias("upc")
    )
    if known_yogurt_upcs is not None:
        known = (
            known_yogurt_upcs.select("upc")
            .unique()
            .with_columns(pl.lit(True).alias("_retail_yogurt"))
        )
        source = source.join(known, on="upc", how="left", validate="m:1")
        retail_known = pl.col("_retail_yogurt").fill_null(False)
    else:
        retail_known = pl.lit(False)
    module_known = (
        pl.col("product_module_code")
        .cast(pl.Int64, strict=False)
        .is_in([3603, 3612])
        .fill_null(False)
    )
    return source.with_columns((module_known | retail_known).alias("_is_yogurt"))


@server_only
def load_observed_weeks(panel, households, settings, known_yogurt_upcs=None):
    """Aggregate the full shopping panel, restricted to existing demand households.

    One observed week requires at least one recorded shopping trip. Exposure is
    the store with most distinct trips (store code breaks ties). Yogurt totals
    BEFORE retail matching distinguish true zeros from unmatched purchases.
    """
    require_data_path(panel)
    source = pl.scan_parquet(panel)
    dma = getattr(settings, "household_dma_column", "dma_cd")
    required = {
        "household_code",
        "household_size",
        "panel_year",
        "purchase_date",
        "trip_code_uc",
        "store_code_uc",
        "product_module_code",
        "upc",
        "quantity",
        dma,
    }
    missing = required - set(source.collect_schema().names())
    if missing:
        raise ValueError(f"Full shopping panel is missing columns: {sorted(missing)}")
    source = (
        source.filter(
            pl.col("panel_year").is_between(settings.first_year, settings.last_year)
            & (pl.col("household_size").cast(pl.Float64, strict=False) == 1)
            & pl.col("household_code").is_in(pl.Series(households).implode())
        )
        .select(*sorted(required))
        .with_columns(
            pl.col("purchase_date").cast(pl.String).str.slice(0, 10).str.to_date()
        )
    )
    source = source.with_columns(
        (
            pl.col("purchase_date")
            + pl.duration(days=(6 - pl.col("purchase_date").dt.weekday()) % 7)
        ).alias("week")
    )
    source = flag_yogurt_lines(source, known_yogurt_upcs)
    yogurt = pl.col("_is_yogurt")
    quantity = pl.col("quantity").cast(pl.Float64, strict=False)
    # Returns/invalid yogurt quantities cannot establish a true zero.
    invalid = yogurt & (quantity.is_null() | ~quantity.is_finite() | (quantity <= 0))
    stores = (
        source.group_by(["household_code", "week", "store_code_uc"])
        .agg(
            pl.col("trip_code_uc").n_unique().alias("trips"),
            pl.when(yogurt & (quantity > 0))
            .then(quantity)
            .otherwise(0.0)
            .sum()
            .alias("raw_yogurt"),
            invalid.fill_null(False).any().alias("invalid_yogurt"),
            pl.col(dma).first().alias("dma_cd"),
            pl.col(dma).n_unique().alias("dma_values"),
        )
        .collect(engine="streaming")
        .to_pandas()
    )
    if stores.empty:
        raise ValueError("No full-panel weeks for the selected demand households.")
    stores["week"] = pd.to_datetime(stores["week"])
    keys = ["household_code", "week"]
    if (stores["dma_values"] != 1).any() or (
        stores.groupby(keys)["dma_cd"].nunique() != 1
    ).any():
        raise ValueError(
            "Consumer DMA must be unique within each observed household-week."
        )
    totals = stores.groupby(keys, as_index=False).agg(
        raw_yogurt=("raw_yogurt", "sum"), invalid_yogurt=("invalid_yogurt", "any")
    )
    exposure = stores.sort_values(
        keys + ["trips", "store_code_uc"], ascending=[True, True, False, True]
    ).drop_duplicates(keys)[keys + ["store_code_uc", "dma_cd"]]
    return exposure.merge(totals, on=keys, validate="one_to_one")


# === 2. Build arrays for the binary likelihood === #


def prepare_estimation_data(settings, flavors):
    """Read only on server. Keep all weekly states before likelihood exclusions."""
    require_server()
    for path in (settings.sample, settings.panel):
        require_data_path(path)
    sample = pl.scan_parquet(settings.sample)
    columns = sample.collect_schema().names()
    if "flavor" not in columns:
        raise ValueError(
            "Run summary.py through empirics.py to attach flavor labels first."
        )
    sample = sample.filter(
        pl.col("panel_year").is_between(settings.first_year, settings.last_year)
    )
    price_name = next((key for key in ["price", "price_rms"] if key in columns), None)
    if price_name is None:
        raise ValueError("Prepared sample lacks a quoted price column.")
    sample = sample.with_columns(
        pl.col("purchase_date").cast(pl.String).str.slice(0, 10).str.to_date(),
        pl.col(price_name).cast(pl.Float64).alias("_price"),
    )
    sample = sample.with_columns(
        (
            pl.col("purchase_date")
            + pl.duration(days=(6 - pl.col("purchase_date").dt.weekday()) % 7)
        ).alias("week")
    )
    cohort = sample.filter(pl.col("household_size").cast(pl.Float64, strict=False) == 1)
    ids = (
        cohort.select("household_code")
        .unique()
        .collect(engine="streaming")["household_code"]
        .to_numpy()
    )
    calendar = load_observed_weeks(
        settings.panel,
        ids,
        settings,
        known_yogurt_upcs=sample.select("upc")
        .unique()
        .with_columns(normalized_upc_expr()),
    )
    counts = (
        cohort.filter(pl.col("flavor").is_in(flavors))
        .group_by(["household_code", "week", "flavor"])
        .agg(pl.col("quantity").sum())
        .collect(engine="streaming")
        .to_pandas()
    )
    counts["week"] = pd.to_datetime(counts.week)
    counts = counts.pivot(
        index=["household_code", "week"], columns="flavor", values="quantity"
    )
    counts = counts.reindex(columns=flavors, fill_value=0).fillna(0).reset_index()
    calendar["week"] = pd.to_datetime(calendar.week)
    weekly = calendar.merge(
        counts, on=["household_code", "week"], how="left", validate="one_to_one"
    )
    weekly[flavors] = weekly[flavors].fillna(0.0)
    matched = weekly[flavors].sum(axis=1).to_numpy(float)
    if np.any(matched > weekly.raw_yogurt.to_numpy() + 1e-8):
        raise ValueError(
            "Matched yogurt exceeds full-panel yogurt; verify source build."
        )
    # Category participation is known from the full panel even when the flavor
    # basket is incompletely retail-matched. Such weeks omit only the flavor term.
    weekly["purchase"] = (weekly.raw_yogurt > 0).astype(int)
    weekly["state_known"] = (weekly.raw_yogurt > 0) | ~weekly.invalid_yogurt
    flavor_known = np.isclose(matched, weekly.raw_yogurt) & ~weekly.invalid_yogurt
    weekly.loc[~flavor_known, flavors] = 0.0

    # Mean prices for aggregated flavor alternatives for each store-week combo, to construct one price per alternative. Zero-yogurt weeks receive
    # store/week quotes or a same-week DMA fallback, never a time interpolation.
    quotes = (
        sample.filter(pl.col("_price").is_finite() & (pl.col("_price") > 0))
        .select(
            "store_code_uc",
            "week",
            "upc",
            "flavor",
            pl.col("dma_cd").cast(pl.Float64).cast(pl.Int64).alias("dma_cd"),
            "_price",
        )
        .unique()
    )
    store = (
        quotes.select("store_code_uc", "week", "upc", "flavor", "_price")
        .unique()
        .group_by(["store_code_uc", "week", "flavor"])
        .agg(pl.col("_price").mean())
        .collect(engine="streaming")
        .to_pandas()
    )
    store = store.pivot(
        index=["store_code_uc", "week"], columns="flavor", values="_price"
    )
    store = (
        store.reindex(columns=flavors)
        .rename(columns={f: "price_" + f for f in flavors})
        .reset_index()
    )
    store["week"] = pd.to_datetime(store.week)
    market = (
        quotes.group_by(["dma_cd", "week", "flavor"])
        .agg(pl.col("_price").mean())
        .collect(engine="streaming")
        .to_pandas()
    )
    market = market.pivot(index=["dma_cd", "week"], columns="flavor", values="_price")
    market = (
        market.reindex(columns=flavors)
        .rename(columns={f: "market_" + f for f in flavors})
        .reset_index()
    )
    market["week"] = pd.to_datetime(market.week)
    weekly = weekly.merge(
        store, on=["store_code_uc", "week"], how="left", validate="many_to_one"
    )
    weekly = weekly.merge(
        market, on=["dma_cd", "week"], how="left", validate="many_to_one"
    )
    fallback = 0
    for f in flavors:
        missing = ~np.isfinite(weekly["price_" + f]) | (weekly["price_" + f] <= 0)
        usable = (
            missing & np.isfinite(weekly["market_" + f]) & (weekly["market_" + f] > 0)
        )
        fallback += int(usable.sum())
        weekly.loc[usable, "price_" + f] = weekly.loc[usable, "market_" + f]
    weekly = weekly.sort_values(["household_code", "week"]).reset_index(drop=True)
    previous = weekly.groupby("household_code").purchase.shift()
    previous_known = (
        weekly.groupby("household_code").state_known.shift().fillna(False).astype(bool)
    )
    weekly["history_sign"] = 1 - 2 * previous
    first = weekly.drop_duplicates("household_code", keep="first").copy()
    prices = weekly[["price_" + f for f in flavors]].to_numpy(float)
    covered = np.isfinite(prices).all(axis=1) & (prices > 0).all(axis=1)
    valid = covered & weekly.state_known.to_numpy() & previous_known.to_numpy()
    scoring = weekly.loc[valid].copy()
    eligible = scoring.groupby("household_code").size()
    eligible = eligible[eligible >= 2].index
    scoring = scoring[scoring.household_code.isin(eligible)].copy()
    first = first[first.household_code.isin(eligible)].copy()
    unknown_initial = int((~first.state_known).sum())
    eligible = first.loc[first.state_known, "household_code"]
    first = first[first.state_known].copy()
    scoring = scoring[scoring.household_code.isin(eligible)].copy()
    if scoring.empty:
        raise ValueError(
            "No usable households after weekly state/price coverage checks."
        )
    labels = sorted(scoring.household_code.unique())
    data = dict(
        hh=pd.Categorical(scoring.household_code, categories=labels).codes,
        n_households=len(labels),
        prices=scoring[["price_" + f for f in flavors]].to_numpy(float),
        available=np.ones((len(scoring), 3), dtype=bool),
        purchase=scoring.purchase.to_numpy(float),
        history_sign=scoring.history_sign.to_numpy(float),
    )
    audit = dict(
        observation_unit="observed shopping week; all trips within week pooled",
        timing="consecutive observed shopping weeks; no adjacency requirement",
        observed_weeks=len(weekly),
        scoring_weeks=len(scoring),
        cohort_households=len(ids),
        fitted_households=len(labels),
        initial_inside=int(first.purchase.sum()),
        initial_outside=int((1 - first.purchase).sum()),
        excluded_unknown_initial=unknown_initial,
        zero_yogurt_scoring_weeks=int((scoring.purchase == 0).sum()),
        category_only_scoring_weeks=int(
            ((scoring.purchase == 1) & (scoring[flavors].sum(axis=1) == 0)).sum()
        ),
        market_price_fallback_cells=fallback,
        excluded_price_coverage_weeks=int((~covered).sum()),
        cohort="existing single-person matched-yogurt cohort; not expanded to never-yogurt households",
        price_exposure="mean quoted UPC price per flavor/store/week; same-week DMA fallback",
        history="previous actual observed shopping week, constructed before price exclusions",
    )
    return data, audit


# === 3. Calculate the likelihood and its gradient === #

PARAMETERS = [
    "inside_constant",
    "beta_berry",
    "beta_plain",
    "mu_log_minus_alpha",
    "sd_log_minus_alpha",
    "mean_novelty",
    "sd_novelty",
]
FLAVORS = ["other", "berry", "plain"]


def logsumexp(x, axis=None, keepdims=False):
    maximum = np.max(x, axis=axis, keepdims=True)
    result = maximum + np.log(np.exp(x - maximum).sum(axis=axis, keepdims=True))
    return result if keepdims else np.squeeze(result, axis=axis)


def draws(number, seed):
    if number < 2 or number % 2:
        raise ValueError("Need an even integration draw count >=2.")
    half = np.random.default_rng(seed).standard_normal((number // 2, 2))
    return np.vstack([half, -half])


def objective(theta, data, integration, household=False):
    """Mean negative household log likelihood and analytic score.

    One Bernoulli outcome per observed shopping week: any yogurt or no yogurt.
    Flavor utilities enter only through their inclusive value. Neither package
    quantity nor which flavor was purchased defines the binary outcome or history.
    """
    b0, berry, plain, mu_a, sd_a, mu_g, sd_g = theta
    beta = b0 + np.array([0.0, berry, plain])
    hh, n = data["hh"], data["n_households"]
    sign = data["history_sign"]
    likelihoods, gradients = [], []
    for za, zg in integration:
        alpha = -np.exp(mu_a + sd_a * za)
        gamma = mu_g + sd_g * zg
        utility = beta + alpha * data["prices"] + gamma * sign[:, None]
        utility = np.where(data["available"], utility, -np.inf)
        all_utility = np.column_stack([utility, np.zeros(len(hh))])
        logp = all_utility - logsumexp(all_utility, axis=1, keepdims=True)
        purchase = data["purchase"]
        inside_lse = logsumexp(utility, axis=1, keepdims=True)
        log_category = inside_lse[:, 0] - logsumexp(all_utility, axis=1)
        ll = purchase * log_category + (1 - purchase) * logp[:, 3]
        likelihoods.append(np.bincount(hh, weights=ll, minlength=n))
        conditional = np.exp(utility - inside_lse)
        residual = purchase[:, None] * conditional - np.exp(logp[:, :3])
        intercept_score = residual.sum(axis=1)
        price_score = alpha * (residual * data["prices"]).sum(axis=1)
        gamma_score = sign * intercept_score
        scores = [
            intercept_score,
            residual[:, 1],
            residual[:, 2],
            price_score,
            price_score * za,
            gamma_score,
            gamma_score * zg,
        ]
        gradients.append(
            np.column_stack(
                [np.bincount(hh, weights=score, minlength=n) for score in scores]
            )
        )
    likelihoods = np.asarray(likelihoods)
    normalizer = logsumexp(likelihoods, axis=0)
    posterior = np.exp(likelihoods - normalizer)
    score = (posterior[:, :, None] * np.asarray(gradients)).sum(axis=0)
    loglike = normalizer - np.log(len(integration))
    if household:
        return loglike, score
    return -float(loglike.mean()), -score.mean(axis=0)


def pooled_prediction(theta, data, integration, return_participation=False):
    """Aggregate fit checks only; caller aggregates before persisting anything."""
    b0, berry, plain, mu_a, sd_a, mu_g, sd_g = theta
    beta = b0 + np.array([0.0, berry, plain])
    probability = np.zeros((len(data["hh"]), 4))
    participation = np.zeros(len(data["hh"]))
    for za, zg in integration:
        u = beta - np.exp(mu_a + sd_a * za) * data["prices"]
        u += (mu_g + sd_g * zg) * data["history_sign"][:, None]
        u = np.where(data["available"], u, -np.inf)
        u = np.column_stack([u, np.zeros(len(u))])
        current = np.exp(u - logsumexp(u, axis=1, keepdims=True))
        probability += current / len(integration)
        participation += current[:, :3].sum(axis=1) / len(integration)
    return (probability, participation) if return_participation else probability


# === 4. Optional parallel evaluation of complete household histories === #

_blocks = None
_score = None


def partition_households(data, workers):
    ranges = np.array_split(
        np.arange(data["n_households"]), min(workers, data["n_households"])
    )
    blocks = []
    rows = len(data["hh"])
    for ids in ranges:
        selected = np.flatnonzero((data["hh"] >= ids[0]) & (data["hh"] <= ids[-1]))
        block = {}
        for key, value in data.items():
            if key == "labels":
                block[key] = value[ids]
            elif isinstance(value, np.ndarray) and value.ndim and len(value) == rows:
                block[key] = value[selected]
            else:
                block[key] = value
        block["hh"] = data["hh"][selected] - ids[0]
        block["n_households"] = len(ids)
        blocks.append(block)
    return blocks


def _evaluate(arguments):
    index, theta, draws, model = arguments
    block = _blocks[index]
    value, gradient = _score(theta, block, draws, model)
    return block["n_households"], value, gradient


@contextmanager
def parallel_objective(estimation, data, workers):
    """Linux fork shares read-only inputs; return only aggregate scores."""
    global _blocks, _score
    if workers <= 1:
        yield
        return
    if "fork" not in mp.get_all_start_methods():
        raise RuntimeError(
            "Parallel empirical score requires Linux fork on the research server."
        )
    _blocks = partition_households(data, workers)
    original = estimation.demand_objective_gradient
    _score = original
    # Launch before replacing the objective: workers retain the serial function.
    pool = mp.get_context("fork").Pool(len(_blocks))

    def objective(theta, candidate_data, draws, model, household=False):
        if household or candidate_data is not data:
            return original(theta, candidate_data, draws, model, household=household)
        results = pool.map(
            _evaluate, [(i, theta, draws, model) for i in range(len(_blocks))]
        )
        total = sum(n for n, _, _ in results)
        return (
            sum(n * value for n, value, _ in results) / total,
            sum(n * gradient for n, _, gradient in results) / total,
        )

    estimation.demand_objective_gradient = objective
    try:
        yield
    finally:
        estimation.demand_objective_gradient = original
        pool.close()
        pool.join()
        _blocks = None
        _score = None


# === 5. Estimate parameters and write the aggregate results === #


@server_only
def estimate(settings, output):
    output.mkdir(parents=True)
    data, audit = prepare_estimation_data(settings, FLAVORS)
    (output / "sample_audit.json").write_text(json.dumps(audit, indent=2) + "\n")

    # Estimates, if supplied, initialize the search. The new data determine the fit.
    initial = np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.3])
    if settings.starting_estimates is not None:
        require_data_path(settings.starting_estimates)
        prior = pd.read_csv(settings.starting_estimates).set_index("parameter")
        initial = prior.loc[PARAMETERS, "estimate"].to_numpy()
    bounds = [(-20, 20), (-20, 20), (-20, 20), (-6, 3), (0, 3), (-20, 20), (0, 3)]
    lower, upper = np.asarray(bounds).T
    random = np.random.default_rng(settings.seed + 1)

    def evaluate(theta, values, integration, model, household=False):
        return objective(theta, values, integration, household=household)

    adapter = SimpleNamespace(demand_objective_gradient=evaluate)
    with parallel_objective(adapter, data, settings.workers):
        for stage, n_draws, starts in [
            ("quick", settings.quick_draws, 1),
            ("full", settings.draws, settings.starts),
        ]:
            integration = draws(n_draws, settings.seed)
            results = []
            for start in range(starts):
                candidate = (
                    initial
                    if start == 0
                    else initial + random.normal(0.0, 0.2, len(initial))
                )
                candidate = np.clip(candidate, lower + 1e-5, upper - 1e-5)
                result = minimize(
                    adapter.demand_objective_gradient,
                    candidate,
                    args=(data, integration, None),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": settings.maxiter, "ftol": 1e-10, "gtol": 1e-6},
                )
                results.append(result)
                print(
                    f"{stage} start {start + 1}: converged={result.success}, "
                    f"NLL={result.fun * data['n_households']:.4f}",
                    flush=True,
                )
            converged = [
                result
                for result in results
                if result.success and np.isfinite(result.fun)
            ]
            best = min(converged or results, key=lambda result: result.fun)
            initial = best.x
    if not converged:
        raise RuntimeError("No full-draw start converged.")

    distance_to_bound = np.minimum(best.x - lower, upper - best.x)
    estimates = pd.DataFrame(
        {
            "parameter": PARAMETERS,
            "estimate": best.x,
            "at_bound": distance_to_bound < 1e-4,
        }
    )
    estimates.to_csv(output / "point_estimates.csv", index=False)
    fit = {
        "converged": True,
        "draws": settings.draws,
        "seed": settings.seed,
        "negative_log_likelihood": float(best.fun * data["n_households"]),
        "max_absolute_gradient": float(np.max(np.abs(best.jac))),
        "observation": "one binary outcome per observed shopping week",
    }
    (output / "fit_summary.json").write_text(json.dumps(fit, indent=2) + "\n")

    # Average predictions by observed previous category before writing results.
    _, participation = pooled_prediction(
        best.x, data, integration, return_participation=True
    )
    rows = []
    for sign, history in [(-1, "previous yogurt"), (1, "previous no yogurt")]:
        included = data["history_sign"] == sign
        if included.any():
            rows.append(
                {
                    "history": history,
                    "weeks": int(included.sum()),
                    "actual_yogurt_share": data["purchase"][included].mean(),
                    "fitted_yogurt_share": participation[included].mean(),
                }
            )
    pd.DataFrame(rows).to_csv(output / "fit_check_by_history.csv", index=False)
    return estimates, audit
