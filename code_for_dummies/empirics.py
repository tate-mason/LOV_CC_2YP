"""Run the four empirical sections in order on the research server."""

import argparse
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

from data import AVAILABLE_STEPS, clean_data, require_data_path, require_server
from summary import summarize
from estimation import estimate
from pricing import price_yogurt


# ========================= #
# Parameters for this study #
# ========================= #

SERVER = Path("/scratch/dtm63837/Kilts_Panel")
EXTRACTS = SERVER / "nielsen_extracts/nielsen_extracts"
REBUILD = SERVER / "rebuilds/run_49942107"
ORIGINAL_REFERENCE = EXTRACTS / "RMS/Reference_Documentation/2006-2020_Documentation/Latest_Flavor_2010.csv"
STARTING_ESTIMATES = REBUILD / "fits/novelty_only_controlled_quarter_week_of_quarter_fe_50628092/point_estimates.csv"
SUMMARY_EXPORTS = (
    "full_panel_vs_yogurt.tex", "summary_sample_flow.csv", "observed_shopping_week_audit.csv",
    "observed_shopping_week_transitions.csv", "flavor_shares.pdf", "flavor_hhi_histogram.pdf",
    "aggregated_flavors/flavor_transitions.pdf", "aggregated_flavors/yogurt_flavor_shares.tex",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory on server scratch.")
    parser.add_argument("--data-dir", type=Path, default=REBUILD / "data")
    parser.add_argument("--reference", type=Path, help="Server descriptor reference CSV.")
    parser.add_argument("--products-extra", type=Path, help="Optional server supplemental product reference.")
    parser.add_argument("--build-data", action="store_true", help="Rebuild from raw extracts under the new output.")
    parser.add_argument("--panel-raw", type=Path, default=EXTRACTS / "nielsen_extracts/HMS")
    parser.add_argument("--retail-raw", type=Path, default=EXTRACTS / "RMS")
    parser.add_argument("--first-year", type=int, default=2006)
    parser.add_argument("--last-year", type=int, default=2015)
    parser.add_argument("--household-batches", type=int, default=16)
    parser.add_argument("--starting-estimates", type=Path, default=STARTING_ESTIMATES)
    parser.add_argument("--generic-start", action="store_true", help="Start estimation without a prior fit.")
    parser.add_argument("--quick-draws", type=int, default=32)
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=600)
    parser.add_argument("--seed", type=int, default=306)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    require_server()
    data_dir = args.output / "data" if args.build_data else args.data_dir
    recovered = data_dir / "summary_outputs/recovered_flavor_reference.csv"
    for path in (args.output, data_dir, recovered, ORIGINAL_REFERENCE, args.reference,
                 args.products_extra, args.panel_raw, args.retail_raw,
                 None if args.generic_start else args.starting_estimates):
        if path is not None:
            require_data_path(path)
    reference = args.reference or (recovered if recovered.is_file() else ORIGINAL_REFERENCE)
    if args.first_year > args.last_year:
        parser.error("First year must not exceed last year.")
    if min(args.household_batches, args.starts, args.workers, args.maxiter) < 1:
        parser.error("Batch, start, worker, and iteration counts must be positive.")
    if any(draws < 2 or draws % 2 for draws in (args.quick_draws, args.draws)):
        parser.error("Draw counts must be even and at least two.")

    args.output.mkdir(parents=True)
    print(f"Run directory: {args.output}", flush=True)

    # (A) Data cleaning and exact retail matching.
    if args.build_data:
        clean_data(SimpleNamespace(
            data_dir=data_dir, panel_raw=args.panel_raw, retail_raw=args.retail_raw,
            first_year=args.first_year, last_year=args.last_year, convert_annual=True,
            convert_master=True, run_steps=AVAILABLE_STEPS, retail_merged_input=None,
            yogurt_module_codes=[3603, 3612],
        ))

    # (B) Summary statistics and a freshly labeled estimation sample.
    settings = SimpleNamespace(data_dir=data_dir, flavors=reference, products_extra=args.products_extra,
                               first_year=args.first_year, last_year=args.last_year,
                               household_batches=args.household_batches, no_figures=False)
    summary_output = args.output / "summary"
    sample = summarize(settings, summary_output)

    results = args.output / "RESULTS_ONLY"
    for name in SUMMARY_EXPORTS:
        destination = results / "summary" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(summary_output / name, destination)

    # (C) Maximum simulated likelihood on binary shopping-week outcomes.
    settings = SimpleNamespace(
        sample=sample, panel=data_dir / "merged_panel.parquet",
        first_year=args.first_year, last_year=args.last_year, household_dma_column="dma_cd",
        starting_estimates=None if args.generic_start else args.starting_estimates,
        quick_draws=args.quick_draws, draws=args.draws, starts=args.starts, maxiter=args.maxiter,
        seed=args.seed, workers=args.workers,
    )
    estimates, audit = estimate(settings, results / "estimation")

    # (D) Counterfactual prices, revenue, and welfare under two information regimes.
    price_yogurt(results / "pricing", estimates, audit)
    print(f"Aggregate results to bring back: {results}", flush=True)


if __name__ == "__main__":
    main()
