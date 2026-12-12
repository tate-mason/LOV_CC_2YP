"""Run the original controlled novelty fit on Sapelo with corrected UPC labels."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[2]
SIMPLE = CODE / "final_simple"
DRAFT = CODE / "final_draft/writeup/draft_1118"
for folder in (CODE / "privacy", SIMPLE / "experiments", CODE / "final_draft/data_code",
               DRAFT / "appendix", DRAFT / "first_stage_audit"):
    sys.path.insert(0, str(folder))
from server_data_policy import require_data_path, require_server

FLAVORS = ["other", "berry", "plain"]
EXPECTED = dict(spec="novelty_only", flavor_spec="three", observation_mode="observed_panel",
                novelty_measure="previous_share", first_year=2006, last_year=2015, capacity=7,
                draws=128, starts=3, maxiter=600, seed=306, quarterly_first_stage_fe=False,
                quarter_week_of_quarter_fe=True, no_price_control=False,
                price_instrument="within_flavor_equal_dma")
CLASSIFIER_SHA256 = "e9887a24d2ea554a33d7cc83d2d0dcb02a46e6f76694ece8ffc39698cd828cf3"


class RunError(Exception):
    """An error with a message safe for the output log."""


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def source_manifest():
    files = [
        "final_simple/server/run_corrected_novelty.py",
        "final_simple/server/run_corrected_novelty.sh",
        "final_simple/experiments/demand_models.py", "final_simple/experiments/estimate.py",
        "final_simple/demand/estimation.py", "final_simple/demand/observed_weeks.py",
        "final_simple/demand/history.py", "final_simple/flavor_specs.py",
        "final_draft/data_code/summ_stats.py", "privacy/server_data_policy.py",
        "final_draft/writeup/draft_1118/appendix/build_corrected_draft_exhibits.py",
        "final_draft/writeup/draft_1118/appendix/build_observed_discount_results.py",
        "final_draft/writeup/draft_1118/first_stage_audit/first_stage_audit.py",
    ]
    return {name: hashlib.sha256((CODE / name).read_bytes()).hexdigest() for name in files}


def load_baseline(directory):
    for name in ("fit.json", "estimates.csv", "first_stage.csv"):
        require_data_path(directory / name)
        if not (directory / name).is_file():
            raise RunError(f"Archived baseline is missing {name}.")
    fit = json.loads((directory / "fit.json").read_text())
    saved = fit["settings"]
    if (fit["flavors"] != FLAVORS or not fit["converged"]
            or any(saved.get(key) != value for key, value in EXPECTED.items())):
        raise RunError("Archived fit does not match the original controlled configuration.")
    paths = {name: Path(saved[name]) for name in ("sample", "panel", "flavors")}
    for name, path in paths.items():
        require_data_path(path)
        if not path.is_file():
            raise RunError(f"Archived fit's original {name} file is missing.")
    return fit, SimpleNamespace(**EXPECTED, **paths)


def compare_inputs(old, new):
    import numpy as np
    import pandas as pd

    keys = ["household_code", "week"]
    measures = ("novelty_", "available_", "price_", "iv_", "cf_")
    columns = keys + FLAVORS + [prefix + flavor for prefix in measures for flavor in FLAVORS]
    old, new = (frame[columns].set_index(keys, verify_integrity=True) for frame in (old, new))
    common = old.index.intersection(new.index)
    old_hh, new_hh = (frame.index.get_level_values(0).unique() for frame in (old, new))
    counts = dict(
        old_households=len(old_hh), corrected_households=len(new_hh),
        common_households=len(old_hh.intersection(new_hh)),
        old_weeks=len(old), corrected_weeks=len(new), common_weeks=len(common),
    )
    for key, old_total, new_total, overlap in (
        ("households", len(old_hh), len(new_hh), counts["common_households"]),
        ("weeks", len(old), len(new), len(common)),
    ):
        counts[f"{key}_entered"] = new_total - overlap
        counts[f"{key}_exited"] = old_total - overlap
    if common.get_level_values(0).nunique() < 30:
        raise RunError("Too few common households for the matched-input diagnostics.")
    old, new = old.loc[common], new.loc[common]
    if not old[FLAVORS].sum(axis=1).equals(new[FLAVORS].sum(axis=1)):
        raise RunError("Total purchased quantities differ on the common estimation sample.")
    rows = []
    for flavor in FLAVORS:
        for measure, column in [
            ("packages", flavor), ("novelty", "novelty_" + flavor),
            ("available", "available_" + flavor), ("price", "price_" + flavor),
            ("instrument", "iv_" + flavor), ("price_residual", "cf_" + flavor),
        ]:
            mask = np.isfinite(old[column]) & np.isfinite(new[column])
            if measure in {"price", "price_residual"}:
                mask &= old["available_" + flavor] & new["available_" + flavor]
            before = old.loc[mask, column].astype(float)
            after = new.loc[mask, column].astype(float)
            if before.index.get_level_values(0).nunique() < 30:
                continue
            difference = after - before
            changed = ~np.isclose(before, after, rtol=1e-9, atol=1e-10)
            safe_changes = (not changed.any()
                            or before.index[changed].get_level_values(0).nunique() >= 30)
            if safe_changes:
                rows.append(dict(flavor=flavor, measure=measure, weeks=len(before),
                                 old_mean=before.mean(), corrected_mean=after.mean(),
                                 fraction_changed=changed.mean(),
                                 mean_absolute_change=difference.abs().mean()))
    return counts, pd.DataFrame(rows)


def first_stage_diagnostics(frame, first_stage, base):
    import numpy as np
    import pandas as pd
    from first_stage_audit import stage_statistics

    archived = first_stage.set_index("flavor")
    rows = []
    for flavor in FLAVORS:
        price, iv = "price_" + flavor, "iv_" + flavor
        sample = frame.loc[frame["available_" + flavor]].rename(columns={iv: "iv"})
        quarter = sample.week.dt.to_period("Q")
        slot = (sample.week - quarter.dt.start_time).dt.days // 7 + 1
        novelty = ["xi_" + name for name in FLAVORS]
        values = sample[[price, "iv", *novelty]].to_numpy(float)
        within = base.absorb_effects(values, [quarter, slot, sample.dma_cd])
        controls, targets = within[:, 2:], within[:, :2]
        partial = targets - controls @ np.linalg.lstsq(controls, targets, rcond=None)[0]
        result = stage_statistics(sample, partial)
        keys = ["slope", "se_household", "F_household", "partial_R2", "observations"]
        expected = archived.loc[flavor, ["iv_coefficient", "iv_cluster_se", "iv_cluster_F",
                                        "partial_R2", "observations"]].to_numpy(float)
        if not np.allclose([result[key] for key in keys], expected,
                           rtol=1e-6, atol=1e-8, equal_nan=True):
            raise RunError(f"{flavor.title()} clustered diagnostic failed first-stage replication.")
        y, z = partial.T
        residual = sample["cf_" + flavor].to_numpy()
        if not np.allclose(residual, y - result["slope"] * z, rtol=1e-7, atol=1e-8):
            raise RunError(f"{flavor.title()} control residual failed validation.")
        rows.append(dict(flavor=flavor, residual_mean=residual.mean(),
                         residual_sd=residual.std(), **result))
    return pd.DataFrame(rows)


def render_and_compare(output, baseline_dir, baseline_fit, base):
    import numpy as np
    import pandas as pd
    from build_corrected_draft_exhibits import write_rows
    from build_observed_discount_results import plot_gamma, update_tables, write_wtp
    from demand_models import alpha_moments

    fit_dir = output / "fit"
    fit = json.loads((fit_dir / "fit.json").read_text())
    estimates = pd.read_csv(fit_dir / "estimates.csv").set_index("parameter")
    old = pd.read_csv(baseline_dir / "estimates.csv").set_index("parameter")
    columns = ["estimate", "std_error"]
    comparison = old.reindex(columns=columns).add_prefix("old_").join(
        estimates.reindex(columns=columns).add_prefix("corrected_"), how="outer")
    for label, table in (("old", old), ("corrected", estimates)):
        parameters = table.estimate.to_dict()
        moments = alpha_moments(parameters)
        moments["median_alpha"] = float(-np.exp(parameters["mu_log_minus_alpha"]))
        for name, value in moments.items():
            comparison.loc[name, label + "_estimate"] = value
    comparison.to_csv(output / "parameter_comparison.csv")
    comparison.loc[["mean_alpha", "median_alpha", "population_sd_alpha"],
                   ["corrected_estimate"]].to_csv(output / "price_sensitivity_moments.csv")
    first = pd.read_csv(fit_dir / "first_stage.csv").set_index("flavor")
    old_first = pd.read_csv(baseline_dir / "first_stage.csv").set_index("flavor")
    old_first.add_prefix("old_").join(first.add_prefix("corrected_")).to_csv(
        output / "first_stage_comparison.csv")
    write_json(output / "fit_comparison.json", {
        label: {key: record[key] for key in ("households", "weeks", "nll", "converged", "inference")}
        for label, record in (("old", baseline_fit), ("corrected", fit))
    })
    if not fit["converged"]:
        raise RunError("All optimizer starts failed to converge. See optimization.json.")
    if "std_error" in estimates and (fit_dir / "covariance.csv").is_file():
        update_tables(fit_dir, output, estimates)
        preserve_note_layout(output, "demand-estimates.tex")
    else:
        write_wtp(output, estimates)
    preserve_note_layout(output, "implied_wtp.tex")
    base.implied_wtp(estimates.reset_index(), habit_weight=0.).to_csv(
        output / "implied_wtp.csv", index=False)
    write_rows(output, "first-stage.tex", [
        [flavor.title(), f"{r.iv_coefficient:.4f}", f"{r.iv_cluster_se:.4f}",
         f"{r.iv_cluster_F:,.1f}", f"{r.partial_R2:.4f}", f"{int(r.observations):,}"]
        for flavor, r in first.loc[["plain", "berry", "other"]].iterrows()
    ])
    mean, sd = estimates.loc[["mean_novelty", "sd_novelty"], "estimate"]
    if sd > 0:
        plot_gamma(mean, sd, output)
    else:
        gamma = estimates.reset_index().replace(
            {"parameter": {"mean_novelty": "mean_gamma", "sd_novelty": "sd_gamma"}})
        base.plot_gamma_distribution(gamma, output)
    if "std_error" not in estimates or not (fit_dir / "covariance.csv").is_file():
        raise RunError("Fit converged, but the original Hessian inference was unavailable. See fit/fit.json.")


def preserve_note_layout(output, filename):
    """Use the archived exhibit's note wrapper with the legacy renderer's numbers."""
    from build_corrected_draft_exhibits import TEMPLATES

    path = output / filename
    marker = r"\textit{Note:}"
    template_before, template_after = (TEMPLATES / filename).read_text().split(marker, 1)
    rendered_before, rendered_after = path.read_text().split(marker, 1)
    end_rows = r"\bottomrule"
    rendered_rows = rendered_before.split(end_rows, 1)[0]
    archived_wrapper = template_before.split(end_rows, 1)[1]
    rendered_note = rendered_after.split("\n", 1)[0]
    archived_footer = template_after.split("\n", 1)[1]
    path.write_text(rendered_rows + end_rows + archived_wrapper
                    + marker + rendered_note + "\n" + archived_footer)


def run(args, status):
    import numpy as np
    import pandas as pd
    from estimate import run as estimate
    import estimation as base
    from summ_stats import flavor_reference

    baseline_fit, settings = load_baseline(args.baseline_fit)
    sources = source_manifest()
    if sources["final_simple/flavor_specs.py"] != CLASSIFIER_SHA256:
        raise RunError("Classifier source does not match the audited corrected version.")
    manifest = dict(
        settings=dict(EXPECTED, novelty_measure="last_purchase_share"), classifier_revision="5a0f5bb8aaedcfb1835182fd1a58ba89d19881ff",
        code_revision=args.code_revision, source_sha256=sources,
        baseline_fit_sha256=hashlib.sha256((args.baseline_fit / "fit.json").read_bytes()).hexdigest(),
        likelihood="demand_models.objective: count-weighted multinomial by household",
        novelty="estimation.add_stocks: 1 minus last nonempty basket share across all gaps, zero before first purchase",
        outside="estimation.prepare_data: max(7 - packages, 0)",
        first_stage=("estimation.add_price_controls: separate flavor OLS, DMA, year-quarter "
                     "and recurring week-of-quarter effects, all three novelty controls, "
                     "dollar residuals with one shared utility coefficient"),
        instrument="estimation.add_within_flavor_instruments: equal-weight other-DMA means",
        integration="128 fixed antithetic draws, two independent standard normal dimensions",
        optimizer=("L-BFGS-B, analytic gradient, ftol=1e-10, gtol=1e-6; start with all "
                   "SDs 0.3 and other parameters 0; later starts use clipped Gaussian "
                   "perturbations with SD 0.5 and seed 307"),
        bounds={"SD": [0., 3.], "mu_log_minus_alpha": [-6., 3.], "other": [-20., 20.]},
    )
    status["phase"] = "rebuild corrected UPC mapping in server memory"
    mapping = flavor_reference(args.descriptor_reference)
    manifest["resolved_mapping_sha256"] = hashlib.sha256(
        mapping.select("upc", "flavor").sort("upc").write_csv().encode()).hexdigest()
    write_json(args.output / "preflight.json", manifest)
    print("Preflight verified. See preflight.json.", flush=True)

    status["phase"] = "reproduce original estimation sample and first stages"
    original = SimpleNamespace(**vars(settings), habit_weight=0., max_households=None,
                               household_dma_column="dma_cd", products_extra=None)
    old = base.prepare_data(original)
    if len(old) != baseline_fit["weeks"] or old.household_code.nunique() != baseline_fit["households"]:
        raise RunError("Original inputs did not reproduce the archived household and week totals.")
    old, old_stage = base.add_price_controls(old)
    archived = pd.read_csv(args.baseline_fit / "first_stage.csv").set_index("flavor")
    check = old_stage.set_index("flavor").reindex_like(archived)
    if not np.allclose(check, archived, rtol=1e-6, atol=1e-8, equal_nan=True):
        raise RunError("Original inputs did not reproduce the archived first-stage statistics.")

    def validate(frame, data, first_stage):
        nonlocal old
        status["phase"] = "validate corrected inputs and first stages"
        if not data["control"] or set(first_stage.flavor) != set(FLAVORS):
            raise RunError("Three first stages and their utility residuals are required.")
        inside = data["counts"][:, :3].sum(axis=1)
        if not np.array_equal(data["counts"][:, 3], np.maximum(7 - inside, 0)):
            raise RunError("Outside counts failed validation.")
        novelty = data["novelty"]
        sums = novelty.sum(axis=1)
        # Filtered weeks may contain purchases. Once history exists it cannot disappear.
        seen = pd.Series((inside > 0) | (sums > 0)).groupby(
            frame["household_code"].to_numpy(), sort=False).cummax()
        prior = seen.groupby(frame["household_code"].to_numpy(), sort=False).shift(fill_value=False)
        if not np.isclose(sums[prior.to_numpy()], 2).all():
            raise RunError("Novelty history was lost after a yogurt purchase.")
        if (not np.array_equal(data["xi"], novelty) or not np.isfinite(novelty).all()
                or (novelty < -1e-10).any() or (novelty > 1 + 1e-10).any()
                or not (np.isclose(sums, 0) | np.isclose(sums, 2)).all()):
            raise RunError("Flavor-specific basket-share novelty failed validation.")
        if not ((novelty > 1e-10) & (novelty < 1 - 1e-10)).any():
            raise RunError("No fractional novelty on the corrected estimation sample.")
        first_stage_diagnostics(frame, first_stage, base).to_csv(
            args.output / "first_stage_cluster_diagnostics.csv", index=False, na_rep="undefined")
        overlap, inputs = compare_inputs(old, frame)
        inputs.to_csv(args.output / "matched_input_comparison.csv", index=False)
        write_json(args.output / "sample_comparison.json", dict(
            **overlap, old_calendar=old.attrs["calendar_audit"],
            corrected_calendar=frame.attrs["calendar_audit"]))
        old = None
        status["phase"] = "optimize original controlled simulated likelihood and compute inference"
        print("Input and first-stage checks passed. Starting three 128-draw optimizations.", flush=True)

    status["phase"] = "prepare corrected controlled estimation sample"
    diagnostics = {}
    # Only the archived replication above uses calendar-adjacent shares.
    settings.novelty_measure = "last_purchase_share"
    settings.output = args.output / "fit"
    estimate(settings, resolved_flavors=mapping, validate_inputs=validate, diagnostics=diagnostics)
    write_json(args.output / "optimization.json", diagnostics)
    status["phase"] = "compare fits and render original demand exhibits"
    render_and_compare(args.output, args.baseline_fit, baseline_fit, base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline_fit", "descriptor_reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    try:
        require_server()
        for path in (args.baseline_fit, args.descriptor_reference, args.output):
            require_data_path(path)
        if not args.output.name.startswith("novelty_last_purchase_"):
            raise RunError("Choose a new output directory with prefix novelty_last_purchase_.")
        if not args.descriptor_reference.is_file():
            raise RunError("The corrected descriptor reference does not exist.")
        args.output.mkdir(parents=False, exist_ok=False, mode=0o700)
    except (OSError, RunError) as error:
        print(f"Output preflight failed. {error}", flush=True)
        return 1
    status = dict(status="running", phase="validate original run configuration")
    write_json(args.output / "execution_status.json", status)
    with (args.output / "execution.log").open("x", buffering=1) as log, open("/dev/null", "w") as discard:
        with redirect_stdout(log), redirect_stderr(discard):
            try:
                run(args, status)
            except Exception as error:
                safe_messages = {
                    "Corrected mapping does not cover the original eligible quote universe.",
                    "Merged purchase table has missing or invalid flavor labels.",
                    "Conflicting merged prices or flavors for the same store/week/UPC.",
                }
                detail = (str(error) if isinstance(error, RunError) or str(error) in safe_messages
                          else type(error).__name__)
                status.update(status="failed", detail=detail)
                print(f"Failed during {status['phase']}. {detail}", flush=True)
            else:
                status.update(status="complete")
                print("Completed corrected controlled demand estimation.", flush=True)
    write_json(args.output / "execution_status.json", status)
    print(f"{status['status']}: {args.output / 'execution_status.json'}", flush=True)
    return 0 if status["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
