"""Build the aggregate shopping table for a completed corrected demand fit."""
import argparse
import hashlib
import json
from pathlib import Path

from run_corrected_novelty import (CLASSIFIER_SHA256, CODE, DRAFT, EXPECTED, FLAVORS,
                                   RunError, require_data_path, require_server)


TEMPLATE = DRAFT / "assets/plain_untrimmed_20261130/full_panel_vs_yogurt.tex"
MIN_HOUSEHOLDS = 30


def reconstruct(fit_dir, reference):
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    from demand_models import draws, names, objective
    from estimate import base
    from summ_stats import flavor_reference

    def fit_file(name):
        path = fit_dir / name
        require_data_path(path)
        return path

    status = json.loads(fit_file("execution_status.json").read_text())
    manifest = json.loads(fit_file("preflight.json").read_text())
    fit = json.loads(fit_file("fit/fit.json").read_text())
    saved = fit["settings"]
    if (status["status"] != "complete" or not fit["converged"] or fit["flavors"] != FLAVORS
            or any(saved.get(key) != value for key, value in EXPECTED.items())):
        raise RunError("A completed, converged corrected controlled demand fit is required.")
    sources = manifest["source_sha256"]
    for relative in ("final_simple/flavor_specs.py", "final_simple/demand/estimation.py",
                     "final_simple/demand/observed_weeks.py", "final_simple/demand/history.py",
                     "final_simple/experiments/demand_models.py"):
        if hashlib.sha256((CODE / relative).read_bytes()).hexdigest() != sources[relative]:
            raise RunError("Likelihood or panel construction source differs from the saved fit.")
    if sources["final_simple/flavor_specs.py"] != CLASSIFIER_SHA256:
        raise RunError("Fit does not use the audited classifier.")
    mapping = flavor_reference(reference)
    digest = hashlib.sha256(mapping.select("upc", "flavor").sort("upc").write_csv().encode()).hexdigest()
    if digest != manifest["resolved_mapping_sha256"]:
        raise RunError("Resolved mapping does not match the completed demand fit.")
    inputs = {name: Path(saved[name]) for name in ("sample", "panel", "flavors")}
    for path in inputs.values():
        require_data_path(path)
    settings = SimpleNamespace(**EXPECTED, **inputs, habit_weight=0., max_households=None,
                               household_dma_column="dma_cd", products_extra=None)
    frame = base.prepare_data(settings, resolved_flavors=mapping)
    frame, first = base.add_price_controls(frame)
    data = base.make_arrays(frame, EXPECTED["capacity"])
    if (not data["control"] or len(frame) != fit["weeks"]
            or data["n_households"] != fit["households"]):
        raise RunError("Reconstructed likelihood sample totals differ from the completed fit.")
    archive = pd.read_csv(fit_file("fit/first_stage.csv")).set_index("flavor")
    if not np.allclose(first.set_index("flavor").reindex_like(archive), archive,
                       rtol=1e-6, atol=1e-8, equal_nan=True):
        raise RunError("Reconstructed first stages differ from the completed fit.")
    parameters = names(EXPECTED["spec"], FLAVORS, True)
    theta = pd.read_csv(fit_file("fit/point_estimates.csv")).set_index("parameter")
    integration = draws(EXPECTED["draws"], EXPECTED["seed"], EXPECTED["spec"], FLAVORS)
    value, _ = objective(theta.loc[parameters, "estimate"].to_numpy(), data,
                         integration, EXPECTED["spec"], FLAVORS)
    if not np.isclose(value * data["n_households"], fit["nll"], rtol=1e-9, atol=1e-5):
        raise RunError("Likelihood evaluated at the saved estimates did not reproduce the saved objective.")
    return settings, data["labels"]


def summaries(households):
    """Collect one aggregate row per column, with cell counts for suppression."""
    import polars as pl

    trip_rate = pl.col("trips") / pl.col("shopping_weeks")
    expressions = [
        pl.len().alias("count"), pl.col("observed_years").mean().alias("years"),
        pl.col("shopping_weeks").mean().alias("weeks"), pl.col("trips").mean().alias("trips"),
        trip_rate.filter(pl.col("shopping_weeks") > 0).mean().alias("trip_rate"),
        pl.col("distinct_upcs").mean().alias("upcs"),
    ]
    for field in ("head_age", "income"):
        code = pl.col(field).cast(pl.Float64, strict=False)
        code = code.filter(code.is_finite() & (code > 0))
        expressions.extend([code.count().alias(field + "_n"), code.median().alias(field),
                            code.quantile(.25, interpolation="nearest").alias(field + "_lo"),
                            code.quantile(.75, interpolation="nearest").alias(field + "_hi")])
    for field, codes in (("race_original", ("1", "2", "3", "4")),
                         ("hispanic_origin", ("1", "2"))):
        expressions.extend((pl.col(field) == code).sum().alias(field + code) for code in codes)
    return households.select(expressions).collect(engine="streaming").row(0, named=True)


def render(full, cohort):
    fields = ("count", "years", "weeks", "trips", "trip_rate", "upcs", "head_age", "income",
              "race_original1", "race_original2", "race_original3", "race_original4",
              "hispanic_origin1")
    if min(cohort["count"], full["count"] - cohort["count"]) < MIN_HOUSEHOLDS:
        raise RunError("Too few households to release the shopping table.")

    def cell(stats, field):
        if field == "count":
            return f"{stats[field]:,d}"
        if field in ("head_age", "income"):
            if stats[field + "_n"] < MIN_HOUSEHOLDS:
                return "--"
            return f"{stats[field]:g} [{stats[field + '_lo']:g}--{stats[field + '_hi']:g}]"
        if field.startswith(("race_original", "hispanic_origin")):
            count, denom = stats[field], stats["count"]
            if min(count, denom - count) < MIN_HOUSEHOLDS:
                return "--"
            return f"{100 * count / denom:.2f}"
        return f"{stats[field]:.2f}"

    race = fields[8:12]
    def small_comparison_cell(field):
        count = full[field] - cohort[field]
        complement = full["count"] - cohort["count"]
        return min(count, complement - count) < MIN_HOUSEHOLDS

    suppress_race = any(
        small_comparison_cell(field) or any(cell(stats, field) == "--" for stats in (full, cohort))
        for field in race)
    suppress_hispanic = small_comparison_cell("hispanic_origin1") or any(
        cell(stats, "hispanic_origin1") == "--" for stats in (full, cohort))
    lines = TEMPLATE.read_text().splitlines(keepends=True)
    labels = [i for i, line in enumerate(lines) if " & " in line and not line.startswith("Measure")]
    if len(labels) != len(fields):
        raise RunError("The archived table layout has unexpected rows.")
    for i, field in zip(labels, fields):
        label = lines[i].split(" & ", 1)[0]
        all_cell, cohort_cell = cell(full, field), cell(cohort, field)
        if (suppress_race and field in race) or (suppress_hispanic and field == "hispanic_origin1"):
            all_cell = cohort_cell = "--"
        lines[i] = f"{label} & {all_cell} & {cohort_cell}" + r" \\" + "\n"
    return "".join(lines).replace("Repeat matched yogurt", "Demand estimation sample").replace(
        "overall and for repeat matched yogurt buyers", "overall and for the demand estimation sample")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit_dir", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    phase = "validating server paths"
    try:
        require_server()
        for path in (args.fit_dir, args.reference, args.output):
            require_data_path(path)
        if args.output.name != "full_panel_vs_yogurt.tex" or args.output.exists():
            raise RunError("Choose a new output named full_panel_vs_yogurt.tex.")
        phase = "reproducing the fitted likelihood"
        settings, labels = reconstruct(args.fit_dir, args.reference)
        print("Fitted likelihood reproduced. Computing all-category cohort summaries.", flush=True)
        phase = "summarizing the full panel and retained households"
        import polars as pl
        from summ_stats import household_summary, scan_purchases, single_person_purchases

        panel = single_person_purchases(scan_purchases(settings.panel, settings.first_year,
                                                      settings.last_year))
        dtype = panel.collect_schema()["household_code"]
        ids = pl.DataFrame({"household_code": labels.tolist()}).with_columns(
            pl.col("household_code").cast(dtype))
        households = household_summary(panel).collect(engine="streaming")
        cohort = households.join(ids, on="household_code", how="semi")
        if cohort.height != len(labels):
            raise RunError("Some fitted households were absent from the all-category comparison panel.")
        latex = render(summaries(households.lazy()), summaries(cohort.lazy()))
        with args.output.open("x") as output:
            output.write(latex)
    except Exception as error:
        detail = str(error) if isinstance(error, RunError) else type(error).__name__
        print(f"Failed while {phase}. {detail}", flush=True)
        return 1
    print(f"Aggregate LaTeX table: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
