"""Compare aggregate policy and welfare results across price-pair limits."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


TABLE_KEYS = {
    "aggregate_welfare": ["history"],
    "welfare_by_initial_state": ["history"],
    "welfare_by_quintile": ["history", "quintile"],
    "optimal_discounts_by_quintile": ["regime", "quintile", "decision"],
}
MATCHED_SETTINGS = (
    "fitted_inputs_sha256", "corrected_mapping_sha256", "current_calibration",
    "focal_flavor", "central_mass", "points_per_quintile", "discount_bounds",
    "environment_selection", "period_one_objective", "mixture_continuation",
    "welfare_transition", "learning", "optimizer",
)


def compare(runs):
    manifests = [json.loads((run / "manifest.json").read_text()) for run in runs]
    for run, manifest, limit in zip(runs, manifests, (100, 200, 500), strict=True):
        status = json.loads((run / "execution_status.json").read_text())
        if status["status"] != "complete" or manifest["representative_limit"] != limit:
            raise ValueError(f"Expected a completed run with a {limit}-pair limit in {run}")
        for setting in MATCHED_SETTINGS:
            if manifest[setting] != manifests[0][setting]:
                raise ValueError(f"{setting} differs from the 100-pair run in {run}")

    results = []
    for table, keys in TABLE_KEYS.items():
        values = []
        for run in runs:
            data = pd.read_csv(run / f"{table}.csv", dtype={key: str for key in keys},
                               na_values=["undefined"], keep_default_na=False)
            if table == "aggregate_welfare":
                data["history"] = "both"
            numeric = data.set_index(keys, verify_integrity=True).drop(
                columns="targeted_profit_at_least_common", errors="ignore",
            ).replace("", float("nan")).astype(float)
            values.append(numeric.sort_index().sort_index(axis=1))
        baseline = values[0]
        for candidate in values[1:]:
            if not candidate.index.equals(baseline.index) or not candidate.columns.equals(baseline.columns):
                raise ValueError(f"Comparison rows or columns differ in {table}")
        for metric in baseline:
            rows = pd.DataFrame({
                "pairs_100": baseline[metric],
                "pairs_200": values[1][metric],
                "pairs_500": values[2][metric],
                "difference_200_vs_100": values[1][metric] - baseline[metric],
                "difference_500_vs_100": values[2][metric] - baseline[metric],
            })
            results.append(rows.reset_index().assign(table=table, metric=metric))
    columns = ["table", "metric", "history", "quintile", "regime", "decision",
               "pairs_100", "pairs_200", "pairs_500", "difference_200_vs_100",
               "difference_500_vs_100"]
    return pd.concat(results, ignore_index=True)[columns]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for limit in (100, 200, 500):
        parser.add_argument(f"run_{limit}", type=Path)
    args = parser.parse_args()
    try:
        results = compare((args.run_100, args.run_200, args.run_500))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    results.fillna({column: "" for column in ("history", "quintile", "regime", "decision")}).to_csv(
        sys.stdout, index=False, na_rep="undefined",
    )


if __name__ == "__main__":
    main()
