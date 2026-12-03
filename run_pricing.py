#!/usr/bin/env python3
#SBATCH --job-name=simulated_pricing
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/simulated_pricing_%j.log

"""Run the two-period pricing and welfare exercise for plain or berry yogurt."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace


SERVER_ROOT = Path("/scratch/dtm63837/Kilts_Panel")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--focal-flavor", choices=("plain", "berry"), default="plain")
    args = parser.parse_args()
    flavor = args.focal_flavor

    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        parser.exit(1, "Submit this file with sbatch on Sapelo.\n")

    repo = Path(__file__).resolve().parent
    draft = repo / "Code/final_draft/writeup/draft_1118"
    pricing_code = draft / "simulated_discount_pricing"
    sys.path.insert(0, str(repo / "Code/privacy"))
    from server_data_policy import require_data_path, require_server

    require_server()
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = str(Path(os.environ.get("SLURM_TMPDIR", "/tmp"))
                                    / f"simulated_pricing_mpl_{job_id}")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    sys.dont_write_bytecode = True

    # These imports reuse the same calculations as the existing pricing job.
    sys.path.insert(0, str(pricing_code))
    sys.path.insert(0, str(draft / "appendix"))
    import empirical_simulated_discount_pricing as pricing
    import recalibrate_corrected_pricing as checks
    from simulated_discount_outputs import write_results

    fit_directory = SERVER_ROOT / "novelty_corrected_mapping_controlled"
    rebuild = SERVER_ROOT / "rebuilds/run_49942107"
    reference = rebuild / "data/summary_outputs/recovered_flavor_reference.csv"
    require_data_path(reference)
    if not reference.is_file():
        reference = SERVER_ROOT / (
            "nielsen_extracts/nielsen_extracts/RMS/Reference_Documentation/"
            "2006-2020_Documentation/Latest_Flavor_2010.csv"
        )
    output = SERVER_ROOT / f"simulated_{flavor}_pricing_{job_id}"
    for path in (fit_directory, reference, output):
        require_data_path(path)
    output.mkdir(mode=0o700)
    server_only = output / "server_only"
    server_only.mkdir(mode=0o700)
    print(f"Output directory: {output}", flush=True)

    status = {"status": "running", "phase": "load fitted preferences"}
    checks.write_json(output / "execution_status.json", status)
    try:
        # 1. Read the completed demand fit and verify the corrected flavor mapping.
        fit, demand, mapping, input_hashes, mapping_hash = checks.load_corrected(
            fit_directory, reference, focal_flavor=flavor,
        )
        demand = replace(demand, q_after_yogurt=0., switching_to_outside=True)

        # 2. Prepare two observed baseline prices per environment, on Sapelo.
        status["phase"] = "prepare price environments"
        menus, counts = pricing.reconstruct_weekly_prices(
            fit, resolved_flavors=mapping, focal_flavor=flavor,
        )
        all_pairs, environments, method = pricing.build_price_environments(
            menus, checks.LIMIT, focal_flavor=flavor,
        )

        # 3. Solve common and targeted prices. Each price is between zero and
        # its observed baseline. In period two, there is one offer after a
        # purchase and one after an outside choice. In period one, the solver
        # adds the two continuation profits for each type before averaging.
        status["phase"] = "solve and validate prices and welfare"
        policy, welfare, diagnostics = checks.solve(environments, demand)
        alternative = checks.solve(environments, demand, tighter=True)
        report, terminal, firm = checks.validate(
            environments, demand, policy, welfare, diagnostics, alternative,
        )
        checks.write_json(output / "validation.json", report)
        if not report["passed"]:
            raise checks.RunError("Pricing validation failed. See validation.json.")

        # 4. Record the exact sources, parameters and solver settings used.
        this_file = Path(__file__).resolve()
        sources = [
            this_file, Path(pricing.__file__), Path(checks.__file__),
            pricing_code / "simulated_discount_outputs.py",
            draft / "appendix/build_corrected_draft_exhibits.py",
            draft / "appendix/build_observed_discount_results.py",
        ]
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True,
        ).strip()
        checks.write_json(output / "manifest.json", dict(
            code_revision=revision,
            focal_flavor=flavor,
            current_calibration=vars(demand),
            corrected_mapping_sha256=mapping_hash,
            fitted_inputs_sha256=input_hashes,
            source_sha256={
                str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sources
            },
            central_mass=.90,
            points_per_quintile=checks.POINTS,
            discount_bounds=[0., checks.CAP],
            representative_limit=checks.LIMIT,
            mixture_continuation=False,
            learning=False,
            optimizer=dict(grid=checks.GRID, absolute_price_tolerance=checks.TOL),
        ))

        # 5. Save aggregate results. Welfare uses the logsum of both utilities.
        # Total welfare adds consumer surplus to expected two-period profit.
        status["phase"] = "write tables and plots"
        terminal.to_csv(server_only / "terminal_policy.csv", index=False)
        firm.to_csv(server_only / "period_one_firm_objective.csv", index=False)
        settings = SimpleNamespace(points_per_quintile=checks.POINTS,
                                   max_discount=checks.CAP, mixture_continuation=False)
        write_results(
            output, menus, counts, all_pairs, environments, method, policy, welfare,
            diagnostics, demand, True, settings, percentage_plots_only=True,
            focal_flavor=flavor,
        )
        checks.write_exhibits(output, demand, focal_flavor=flavor)
        if flavor == "plain":
            # The shared writer puts the plain baseline exhibits at the top
            # level by default. Keep these on Sapelo for this entry point.
            for filename in ("baseline_price_summary.csv", "baseline-summary.tex",
                             "observed_baseline_price_distribution.pdf"):
                (output / filename).rename(server_only / filename)
    except Exception as error:
        # Library errors may quote research records. Record the safe phase.
        status["status"] = "failed"
        status["detail"] = str(error) if isinstance(error, checks.RunError) else type(error).__name__
    else:
        status = {"status": "complete", "phase": "finished"}

    checks.write_json(output / "execution_status.json", status)
    print(f"{status['status']}: {output / 'execution_status.json'}", flush=True)
    return 0 if status["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
