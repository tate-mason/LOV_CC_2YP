"""Sapelo sensitivity check for the published plain-yogurt policies, job 51001417."""
import csv
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

METRICS = ("consumer_surplus", "profit", "revenue", "total_welfare")


def compare(states, label, inside, outside, unknown=0):
    if inside + outside <= 0:
        raise ValueError("No classified initial states")
    share = inside / (inside + outside)
    result = []
    for metric in METRICS:
        def level(regime):
            key = regime + "_" + metric
            return share * float(states["j"][key]) + (1 - share) * float(states["0"][key])
        uniform, targeted = level("common"), level("targeted")
        if not all(map(math.isfinite, (uniform, targeted))):
            raise ValueError("Invalid welfare levels")
        delta = targeted - uniform
        result.append(dict(initialization=label, inside_share=share, metric=metric,
                           uniform=uniform, targeted=targeted, dollar_change=delta,
                           percent_change=100 * delta / abs(uniform) if uniform else "undefined",
                           inside_count=inside if label != "paper" else "",
                           outside_count=outside if label != "paper" else "",
                           unknown_count=unknown if label != "paper" else ""))
    return result


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "privacy"))
    from server_data_policy import require_server, require_data_path, SERVER_ROOT
    require_server()
    import recalibrate_corrected_pricing as checks
    job = SERVER_ROOT / "novelty_last_purchase_pricing_51001417"

    def checked(path):
        require_data_path(path)
        return path

    manifest = json.loads(checked(job / "manifest.json").read_text())
    run = manifest["demand_run"]
    if (not run.startswith("novelty_last_purchase_") or not run.split("_")[-1].isdigit()
            or Path(run).name != run or manifest.get("focal_flavor", "plain") != "plain"):
        raise ValueError("Unexpected demand run or flavor")
    with checked(job / "welfare_by_initial_state.csv").open() as source:
        states = {row["history"]: row for row in csv.DictReader(source)}
    rows = compare(states, "paper", 1, 1)
    with checked(job / "aggregate_welfare.csv").open() as source:
        published = next(csv.DictReader(source))
    for row in rows:
        for regime, field in (("common", "uniform"), ("targeted", "targeted")):
            if not math.isclose(row[field], float(published[regime + "_" + row["metric"]]),
                                rel_tol=0, abs_tol=1e-10):
                raise ValueError("Equal weights do not reproduce the archived paper results")

    print("Verifying demand fit and flavor mapping", flush=True)
    ref = checked(SERVER_ROOT / "rebuilds/run_49942107/data/summary_outputs/recovered_flavor_reference.csv")
    if not ref.is_file():
        ref = checked(SERVER_ROOT / "nielsen_extracts/nielsen_extracts/RMS/Reference_Documentation"
                      / "2006-2020_Documentation/Latest_Flavor_2010.csv")
    fit, _, mapping, hashes, digest = checks.load_corrected(checked(SERVER_ROOT / run), ref)
    if hashes != manifest["fitted_inputs_sha256"] or digest != manifest["corrected_mapping_sha256"]:
        raise ValueError("Fit or mapping differs from pricing job 51001417")

    print("Reconstructing first choices in server memory", flush=True)
    sys.path.insert(0, str(checks.ROOT / "Code/final_simple/demand"))
    import estimation
    settings = dict(fit["settings"])
    for key in ("sample", "flavors", "panel"):
        settings[key] = checked(Path(settings[key]))
    settings.update(products_extra=None, max_households=None, household_dma_column="dma_cd",
                    habit_weight=0., stock_measure=estimation.DEFAULT_STOCK_MEASURE,
                    stock_retention=estimation.DEFAULT_STOCK_RETENTION)
    collector = {}
    weekly = estimation.prepare_data(SimpleNamespace(**settings), initial_state_collector=collector,
                                     resolved_flavors=mapping)
    first = weekly.sort_values("week").drop_duplicates("household_code").set_index("household_code")
    if len(weekly) != fit["weeks"] or len(first) != fit["households"] or first.plain.isna().any():
        raise ValueError("Reconstructed sample or first choice failed validation")
    inside = int((first.plain > 0).sum())
    rows.extend(compare(states, "first_retained_shopping_week", inside, len(first) - inside))

    # First actual yogurt basket, before price exclusions, limited to fitted households.
    baskets = collector["states"].set_index("household_code").reindex(first.index)
    known = baskets.loc[baskets.state_observed.eq(True)]
    inside = int((known.plain > 0).sum())
    rows.extend(compare(states, "first_yogurt_purchase", inside, len(known) - inside,
                        len(first) - len(known)))
    output = checked(SERVER_ROOT / ("observed_history_51001417_" + os.environ["SLURM_JOB_ID"]))
    output.mkdir(mode=0o700)
    path = checked(output / "comparison.csv")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(path)
    for row in rows:
        if row["metric"] == "total_welfare":
            print(row["initialization"], "plain share", row["inside_share"],
                  "welfare change (%)", row["percent_change"])


if __name__ == "__main__":
    main()
