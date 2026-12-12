"""Recalibrate observed-price discount policies using the completed controlled fit."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import ndtri

import empirical_simulated_discount_pricing as pricing
from empirical_simulated_discount_pricing import DECISIONS, HISTORIES, METRICS, ROOT
from simulated_discount_outputs import write_results

sys.path.insert(0, str(ROOT / "Code/final_simple/server"))
from run_corrected_novelty import (CLASSIFIER_SHA256, EXPECTED, FLAVORS, RunError,
                                   load_baseline, require_data_path, require_server, write_json)

POINTS, LIMIT, CAP = 25, 100, 1.
TOL, GRID = 1e-8, 1001
PROFIT_TOL = 1e-9
PAIR_KEYS = ["baseline_period1", "baseline_period2"]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_corrected(fit_dir, reference, *, focal_flavor="plain"):
    from summ_stats import flavor_reference

    filenames = ("execution_status.json", "preflight.json", "fit/fit.json", "fit/estimates.csv")
    files = {name: fit_dir / name for name in filenames}
    for path in files.values():
        require_data_path(path)
        if not path.is_file():
            raise RunError(f"Missing completed-fit artifact: {path.name}.")
    status, manifest, fit = (json.loads(files[name].read_text()) for name in filenames[:3])
    expected = EXPECTED
    if fit_dir.name.startswith("novelty_last_purchase_"):
        expected = dict(EXPECTED, novelty_measure="last_purchase_share")
    if (status.get("status") != "complete" or not fit.get("converged")
            or fit.get("spec") != "novelty_only" or fit.get("flavors") != FLAVORS
            or manifest.get("settings") != expected
            or any(fit["settings"].get(name) != value for name, value in expected.items())
            or manifest.get("likelihood") != "demand_models.objective: count-weighted multinomial by household"):
        raise RunError("Expected a completed, converged original controlled count-weighted fit.")
    code = ROOT / "Code"
    for name in ("final_simple/flavor_specs.py", "final_simple/experiments/demand_models.py",
                 "final_simple/demand/estimation.py", "final_simple/demand/observed_weeks.py",
                 "final_simple/demand/history.py"):
        if manifest["source_sha256"].get(name) != fingerprint(code / name):
            raise RunError("The saved classifier, likelihood, or panel source differs from this checkout.")
    if fingerprint(code / "final_simple/flavor_specs.py") != CLASSIFIER_SHA256:
        raise RunError("The fit does not use the audited corrected descriptor classifier.")
    demand, controlled = pricing.read_estimates(files["fit/estimates.csv"], focal_flavor=focal_flavor)
    if not controlled:
        raise RunError("Corrected estimates lack the price-control coefficient.")
    mapping = flavor_reference(reference)
    digest = hashlib.sha256(mapping.select("upc", "flavor").sort("upc").write_csv().encode()).hexdigest()
    if digest != manifest["resolved_mapping_sha256"]:
        raise RunError("The reconstructed UPC mapping differs from the completed fit.")
    return fit, demand, mapping, {name: fingerprint(path) for name, path in files.items()}, digest


def solve(environments, demand, *, historical_mixture=False, tighter=False):
    tol, grid = (TOL / 10, 2 * GRID + 1) if tighter else (TOL, GRID)
    return pricing.run_exercise(environments, demand, POINTS, CAP, tol, grid,
                                mixture_continuation=historical_mixture)


def audit_share(price, history, gamma, demand):
    """Compute choice probabilities directly from both binary utility levels."""
    inside = demand.beta + demand.alpha * price + (gamma if history == "0" else 0.)
    outside = gamma if history == "j" else 0.
    return np.exp(inside - np.logaddexp(inside, outside))


def validate(environments, demand, policy, welfare, optimizer, tighter, representative_limit):
    gamma, quintiles, weights = pricing.build_trimmed_empirical_population(demand, POINTS)
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    check(np.isfinite(environments[PAIR_KEYS]).all().all() and (environments[PAIR_KEYS] > 0).all().all(),
          "Invalid positive observed baselines.")
    check(np.isfinite(environments.weight).all() and (environments.weight > 0).all()
          and np.isclose(environments.weight.sum(), 1.) and len(environments) <= representative_limit
          and np.allclose(environments.weight, environments.represented_pairs / environments.represented_pairs.sum()),
          "Invalid environment weights or number of representatives.")
    check(np.isfinite(gamma).all() and np.isfinite(weights).all() and (weights > 0).all()
          and np.isclose(weights.sum(), 1.)
          and all((quintiles == q).sum() == POINTS and np.isclose(weights[quintiles == q].sum(), .2)
                  for q in range(1, 6)), "Incorrect type integration weights.")
    expected_weights = environments.set_index("environment_id").weight
    check(all(np.array_equal(table.environment_weight,
                             table.environment_id.map(expected_weights))
              for table in (policy, welfare, optimizer)), "Inconsistent environment weights.")
    discount = policy.discount_percent / 100
    check(discount.between(0., 1.).all() and (policy.price >= 0.).all()
          and (policy.price <= policy.baseline_price).all()
          and np.allclose(policy.price, policy.baseline_price * (1 - discount), rtol=0, atol=1e-12),
          "Price or discount violates the observed-baseline constraints.")
    check(np.isfinite(welfare.select_dtypes("number")).all().all(), "Nonfinite welfare or profit.")
    for regime in ("common", "targeted"):
        check(np.allclose(welfare[f"{regime}_total_welfare"],
                          welfare[f"{regime}_profit"] + welfare[f"{regime}_consumer_surplus"],
                          rtol=0, atol=1e-12), "Total welfare does not equal consumer surplus plus profit.")

    # Recompute probabilities and objectives under each information set, using
    # the same fixed population weights at every history.
    expected_labels = {"ALL", *(f"Q{q}" for q in range(1, 6))}
    decisions = optimizer.set_index(["environment_id", "quintile", "decision"])
    terminal = []
    firm_values = []
    probabilities_ok, objectives_ok, information_ok = True, True, True
    for environment, group in policy.groupby("environment_id"):
        information_ok &= (set(group.quintile) == expected_labels and len(group) == 24
                           and not group.duplicated(["quintile", "decision"]).any()
                           and group.regime.eq(np.where(group.quintile.eq("ALL"), "common", "targeted")).all())
        if not information_ok:
            break
        for label, rows in group.groupby("quintile"):
            members = np.ones(len(gamma), dtype=bool) if label == "ALL" else quintiles == int(label[1:])
            prices = rows.set_index("decision").price
            population, mass = gamma[members], weights[members]
            probability = {
                step: audit_share(prices[step], history, population, demand)
                for step, history in zip(DECISIONS, HISTORIES * 2)
            }
            for p in probability.values():
                probabilities_ok &= (np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
                                     and np.allclose(p + (1 - p), 1., rtol=0, atol=1e-15))
            share = {step: np.average(p, weights=mass) for step, p in probability.items()}
            continuation = {step: prices[step] * share[step] for step in DECISIONS[2:]}
            for step, value in continuation.items():
                objectives_ok &= np.isclose(value, decisions.loc[(environment, label, step), "objective"],
                                            rtol=0, atol=1e-12)
                terminal.append(dict(environment_id=int(environment), quintile=label, decision=step,
                                     environment_weight=expected_weights.loc[environment],
                                     offered_price=prices[step],
                                     discount_percent=decisions.loc[(environment, label, step), "discount_percent"],
                                     demand_probability=share[step], profit=value))
            inside, outside = (prices[step] * probability[step] for step in DECISIONS[2:])
            for history, step in zip(HISTORIES, DECISIONS[:2]):
                p = probability[step]
                profit_by_type = prices[step] * p + p * inside + (1 - p) * outside
                value = np.average(profit_by_type, weights=mass)
                baseline = rows.loc[rows.decision.eq(step), "baseline_price"].item()
                grid = np.linspace(baseline * (1 - CAP), baseline, 4001)
                grid_share = audit_share(grid[:, None], history, population, demand)
                grid_profit = (grid_share * (grid[:, None] + inside)
                               + (1 - grid_share) * outside)
                grid_gain = float(np.max(np.average(grid_profit, axis=1, weights=mass)) - value)
                objectives_ok &= grid_gain <= 1e-9
                if label != "ALL":
                    evaluation = welfare.loc[
                        welfare.environment_id.eq(environment) & welfare.history.eq(history)
                        & welfare.quintile.eq(label), "targeted_profit"
                    ]
                    objectives_ok &= np.isclose(value, evaluation.item(), rtol=0, atol=1e-12)
                objectives_ok &= np.isclose(value, decisions.loc[(environment, label, step), "objective"],
                                            rtol=0, atol=1e-12)
                firm_values.append(dict(environment_id=environment, history=history, quintile=label,
                                        fixed_belief_objective=value,
                                        maximum_grid_improvement=max(0., grid_gain)))
    # Rebuild both policies' profit and surplus for every actual welfare cell.
    offers = policy.set_index(["environment_id", "quintile", "decision"]).price
    evaluation_error = 0.
    for row in welfare.itertuples(index=False):
        members = quintiles == int(row.quintile[1:])
        population, mass = gamma[members], weights[members]
        first = DECISIONS[HISTORIES.index(row.history)]
        for regime, label in (("common", "ALL"), ("targeted", row.quintile)):
            choices = offers.loc[row.environment_id, label]
            prices = (choices[first], *(choices[step] for step in DECISIONS[2:]))
            probabilities = [audit_share(price, last, population, demand)
                             for price, last in zip(prices, (row.history, *HISTORIES))]
            sums = [
                np.logaddexp(demand.beta + demand.alpha * price
                             + (population if last == "0" else 0.),
                             population if last == "j" else 0.) / (-demand.alpha)
                for price, last in zip(prices, (row.history, *HISTORIES))
            ]
            buy, buy_inside, buy_outside = probabilities
            p1, p2j, p20 = prices
            expected_profit = np.average(
                p1 * buy + buy * p2j * buy_inside + (1 - buy) * p20 * buy_outside,
                weights=mass,
            )
            expected_cs = np.average(sums[0] + buy * sums[1] + (1 - buy) * sums[2], weights=mass)
            evaluation_error = max(evaluation_error,
                                   abs(expected_profit - getattr(row, f"{regime}_profit")),
                                   abs(expected_cs - getattr(row, f"{regime}_consumer_surplus")))
    check(evaluation_error <= 1e-12, "Independent profit or surplus evaluation disagrees.")
    quantified_states = {"j", "0"}
    coverage = welfare.groupby(["environment_id", "history"]).quintile.agg(list)
    check(information_ok and set(policy.environment_id) == set(expected_weights.index)
          and set(welfare.history) == quantified_states
          and len(coverage) == len(expected_weights) * len(quantified_states)
          and all(sorted(groups) == sorted(expected_labels - {"ALL"}) for groups in coverage),
          "Policy does not contain one price per permitted information state or welfare weights differ by history.")
    check(probabilities_ok, "Invalid demand or first-period state probabilities.")
    check(objectives_ok, "Recomputed terminal profit or period-one fixed-belief objective differs.")

    state_summary = pricing.welfare_summary(welfare, ["environment_id", "history"])
    margins = state_summary.dollar_change_profit
    worst = float(margins.min())
    violations = int((margins < -PROFIT_TOL).sum())
    quintile_margins = welfare.targeted_profit - welfare.common_profit
    quintile_violations = int((quintile_margins < -PROFIT_TOL).sum())
    for groups in ([], ["history"], ["history", "quintile"], ["environment_id", "history"]):
        summary = pricing.welfare_summary(welfare, groups)
        for metric in METRICS:
            baseline = summary[f"common_{metric}"].to_numpy()
            dollars = summary[f"targeted_{metric}"].to_numpy() - baseline
            ratios = np.divide(100 * dollars, abs(baseline), out=np.full_like(dollars, np.nan),
                               where=baseline != 0)
            check(np.array_equal(dollars, summary[f"dollar_change_{metric}"])
                  and np.array_equal(ratios, summary[f"pct_change_{metric}"], equal_nan=True),
                  f"Dollar or percentage effects do not reconcile for {metric}.")

    tighter_policy, tighter_welfare, tighter_diagnostics = tighter
    keys = ["environment_id", "quintile", "decision"]
    primary = policy.set_index(keys).sort_index()
    alternate = tighter_policy.set_index(keys).sort_index()
    price_diff = float(np.max(np.abs(primary.price - alternate.price)))
    objective_diff = float(np.max(np.abs(decisions.sort_index().objective
                     - tighter_diagnostics.set_index(keys).sort_index().objective)))
    welfare_cols = [f"{regime}_{metric}" for regime in ("common", "targeted") for metric in METRICS]
    welfare_diff = float(np.max(np.abs(welfare[welfare_cols].to_numpy() - tighter_welfare[welfare_cols].to_numpy())))
    check(price_diff <= 1e-5 and objective_diff <= 1e-8 and welfare_diff <= 1e-6,
          "Prices, objectives, or welfare changed materially on the tighter alternative grid.")
    report = dict(passed=not failures, failures=failures, environment_history_profit_violations=violations,
                  minimum_targeted_minus_common_profit=worst, profit_tolerance=PROFIT_TOL,
                  environment_history_quintile_profit_violations=quintile_violations,
                  minimum_quintile_targeted_minus_common_profit=float(quintile_margins.min()),
                  maximum_independent_evaluation_error=evaluation_error,
                  maximum_price_change_tighter_grid=price_diff,
                  maximum_objective_change_tighter_grid=objective_diff,
                  maximum_welfare_change_tighter_grid=welfare_diff,
                  initial_history_weights={"inside": .5, "outside": .5},
                  alternative_search="Different grid brackets and bounded solver starts, tenfold tighter price tolerance")
    return report, pd.DataFrame(terminal), pd.DataFrame(firm_values)


def write_exhibits(output, demand, *, focal_flavor="plain"):
    from build_corrected_draft_exhibits import plot_welfare_by_initial_history, write_rows, write_welfare_percent_table
    from build_observed_discount_results import plot_gamma

    if demand.gamma_sd > 0:
        plot_gamma(demand.gamma_mean, demand.gamma_sd, output)
    else:
        raise RunError("Corrected switching distribution is a point mass; the original density renderer is undefined.")
    boundaries = np.linspace(.05, .95, 6)
    bounds = demand.gamma_mean + demand.gamma_sd * ndtri(boundaries)
    pd.DataFrame(dict(quintile=np.arange(1, 6), lower_gamma=bounds[:-1], upper_gamma=bounds[1:],
                      weight=.2, integration_points=POINTS)).to_csv(output / "switching_quintiles.csv", index=False)
    baseline_output = output if focal_flavor == "plain" else output / "server_only"
    baselines = pd.read_csv(baseline_output / "baseline_price_summary.csv").set_index("distribution")
    labels = ("Direct store-week menus", "All pairs, period one", "All pairs, period two",
              "Used pairs, period one", "Used pairs, period two")
    write_rows(baseline_output, "baseline-summary.tex", [
        [label, f"{int(row.observations):,}", f"{row['mean']:.2f}",
         f"{row.standard_deviation:.2f}", f"{row.p05:.2f}", f"{row['median']:.2f}", f"{row.p95:.2f}"]
        for label, (_, row) in zip(labels, baselines.iterrows())
    ])
    welfare = pd.read_csv(output / "welfare_by_initial_state.csv", dtype={"history": str}).set_index("history")
    welfare.loc["both"] = pd.read_csv(output / "aggregate_welfare.csv").iloc[0]
    write_welfare_percent_table(welfare, output, focal_flavor=focal_flavor)
    plot_welfare_by_initial_history(welfare, output, labels=("Inside", "Outside", "Both"))


def compare(output, earlier, corrected, old_environments, new_environments, corrected_results,
            *, archived_history=None):
    old_legacy = solve(old_environments, earlier)[1]
    old_mixture = solve(old_environments, earlier, historical_mixture=True)[1]
    earlier_with_entry_only_switching = replace(earlier, q_after_yogurt=corrected.q_after_yogurt)
    old_mixture_entry_only = solve(old_environments, earlier_with_entry_only_switching, historical_mixture=True)[1]
    earlier_with_current_switching = replace(
        earlier_with_entry_only_switching, switching_to_outside=corrected.switching_to_outside,
    )
    old_mixture_current_switching = solve(old_environments, earlier_with_current_switching, historical_mixture=True)[1]
    corrected_old_pairs = solve(old_environments, corrected, historical_mixture=True)[1]
    corrected_mixture = solve(new_environments, corrected, historical_mixture=True)
    cases = {
        "previous_calibration_legacy_objective": old_legacy,
        "previous_calibration_requested_objective": old_mixture,
        "previous_calibration_entry_only_switching": old_mixture_entry_only,
        "previous_calibration_two_way_switching": old_mixture_current_switching,
        "corrected_calibration_previous_pairs": corrected_old_pairs,
        "corrected_calibration_corrected_pairs_historical_objective": corrected_mixture[1],
        "corrected_calibration_corrected_pairs": corrected_results,
    }
    summaries = []
    for name, welfare in cases.items():
        histories = pricing.welfare_summary(welfare, ["history"])
        histories = pd.concat([histories, pricing.welfare_summary(welfare, []).assign(history="both")],
                              ignore_index=True)
        summaries.append(histories.assign(scenario=name))
    stacked = pd.concat(summaries, ignore_index=True)
    stacked.to_csv(output / "pricing_comparison_scenarios.csv", index=False, na_rep="undefined")
    metrics = [f"{kind}_change_{metric}" for kind in ("dollar", "pct") for metric in METRICS]
    values = [part.set_index("history")[metrics] for part in summaries]
    if archived_history is not None:
        archived = pd.read_csv(archived_history, dtype={"history": str}).set_index("history")
        rebuilt = values[0].loc[list(HISTORIES)]
        archived = archived.loc[rebuilt.index, metrics]
        rebuilt.subtract(archived).to_csv(output / "previous_run_reproduction.csv", na_rep="undefined")
        reproduced = np.allclose(rebuilt, archived, atol=1e-6, rtol=1e-6, equal_nan=True)
    else:
        reproduced = None
    pd.concat({label: following - previous for label, previous, following in zip(
        ("period_one_objective", "inside_history_utility", "outside_history_utility",
         "demand_calibration", "price_environments", "persistent_type_objective"),
        values, values[1:])},
        names=["source_of_change"]).to_csv(output / "pricing_comparison_attribution.csv", na_rep="undefined")
    columns = PAIR_KEYS + ["weight"]
    write_json(output / "price_environment_comparison.json", dict(
        identical_representatives_and_weights=old_environments[columns].equals(new_environments[columns]),
        previous_published_welfare_reproduced=None if reproduced is None else bool(reproduced),
        previous_representatives=len(old_environments), corrected_representatives=len(new_environments),
        previous_pair_count=int(old_environments.represented_pairs.sum()),
        corrected_pair_count=int(new_environments.represented_pairs.sum())))
    return reproduced, corrected_mixture


def write_objective_comparison(output, demand, historical, corrected):
    """Compare objectives on the same price environments and fitted distribution."""
    old_policy, old_welfare, _ = historical
    new_policy, new_welfare, _ = corrected
    terminal = list(DECISIONS[2:])
    keys = ["environment_id", "quintile", "decision"]
    old_terminal = old_policy[old_policy.decision.isin(terminal)].set_index(keys).price.sort_index()
    new_terminal = new_policy[new_policy.decision.isin(terminal)].set_index(keys).price.sort_index()
    pd.testing.assert_series_equal(old_terminal, new_terminal, check_exact=True)
    gamma, groups, weights = pricing.build_trimmed_empirical_population(demand, POINTS)
    summaries = []
    for version, policy, welfare in (("job_50741877_replay", old_policy, old_welfare),
                                      ("persistent_types", new_policy, new_welfare)):
        outcomes = pricing.welfare_summary(welfare, ["history", "quintile"])
        for metric in METRICS:
            baseline = outcomes[f"common_{metric}"]
            outcomes[f"{metric}_baseline_negative"] = baseline < 0
            outcomes[f"{metric}_baseline_small"] = baseline.abs() < .001
        prices = policy.set_index(keys).sort_index()
        rows = []
        for (history, quintile), group in welfare.groupby(["history", "quintile"]):
            members = groups == int(quintile[1:])
            step = DECISIONS[HISTORIES.index(history)]
            row = dict(history=history, quintile=quintile)
            for regime, label in (("common", "ALL"), ("targeted", quintile)):
                decisions = prices.xs(label, level="quintile")
                env = group.set_index("environment_id").environment_weight
                for decision, name in ((step, "p1"), (terminal[0], "p2_after_inside"),
                                       (terminal[1], "p2_after_outside")):
                    options = decisions.xs(decision, level="decision").reindex(env.index)
                    row[f"{regime}_{name}"] = np.average(options.price, weights=env)
                    if decision == step:
                        row[f"{regime}_p1_discount_percent"] = np.average(
                            options.discount_percent, weights=env,
                        )
                        buy = audit_share(options.price.to_numpy()[:, None], history, gamma[members], demand)
                        row[f"{regime}_p1_purchase_probability"] = np.average(
                            np.average(buy, axis=1, weights=weights[members]), weights=env,
                        )
            rows.append(row)
        summaries.append(outcomes.merge(pd.DataFrame(rows), on=["history", "quintile"],
                                        validate="one_to_one").assign(objective=version))
    pd.concat(summaries, ignore_index=True).to_csv(
        output / "job_50741877_objective_comparison.csv", index=False, na_rep="undefined",
    )

    archived = pd.read_csv(ROOT / "novelty_corrected_pricing_50741877/welfare_by_quintile.csv")
    keys = ["history", "quintile"]
    metrics = [f"{regime}_{metric}" for regime in ("common", "targeted") for metric in METRICS]
    archived = archived.set_index(keys).sort_index()
    replay = summaries[0].set_index(keys).sort_index()
    return bool(archived.index.equals(replay.index)
                and np.allclose(archived[metrics], replay[metrics], rtol=1e-8, atol=1e-9))


def load_plain_history(args):
    prior, _ = load_baseline(args.prior_fit)
    prior_estimates = args.prior_fit / "estimates.csv"
    archive_name = "simulated_discount_pricing_50629415/welfare_by_initial_state.csv"
    archived_history = args.prior_fit / archive_name
    require_data_path(archived_history)
    if not archived_history.is_file():
        archived_history = ROOT / args.prior_fit.name / archive_name
    if not archived_history.is_file():
        raise RunError("The earlier published aggregate welfare file is missing.")
    earlier, controlled = pricing.read_estimates(prior_estimates)
    if not controlled:
        raise RunError("The earlier comparison fit lacks price control.")
    old_menus, _ = pricing.reconstruct_weekly_prices(prior)
    _, old_environments, _ = pricing.build_price_environments(old_menus, LIMIT)
    return earlier, prior_estimates, archived_history, old_environments


def run(args, status):
    draft = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(draft / "appendix"))
    status["phase"] = "verify completed corrected controlled demand fit"
    fit, demand, mapping, inputs, mapping_hash = load_corrected(
        args.fit_dir, args.reference, focal_flavor=args.focal_flavor,
    )
    demand = replace(demand, q_after_yogurt=0.0, switching_to_outside=True)
    history_manifest = {}
    # Only the calendar-share calibration can reproduce the historical policies.
    measure = fit["settings"]["novelty_measure"]
    replay_history = (measure == "previous_share" and args.focal_flavor == "plain"
                      and args.price_environments == LIMIT)
    if replay_history:
        earlier, prior_estimates, archived_history, old_environments = load_plain_history(args)
        history_manifest = dict(
            previous_fit_sha256=fingerprint(args.prior_fit / "fit.json"),
            previous_estimates_sha256=fingerprint(prior_estimates),
            previous_welfare_sha256=fingerprint(archived_history),
            previous_calibration=vars(earlier),
        )
    status["phase"] = "reconstruct observed store-week prices and seven-day pairs"
    menus, counts = pricing.reconstruct_weekly_prices(
        fit, resolved_flavors=mapping, focal_flavor=args.focal_flavor,
    )
    exact, environments, method = pricing.build_price_environments(
        menus, args.price_environments, focal_flavor=args.focal_flavor,
    )
    if not np.isfinite(environments[PAIR_KEYS]).all().all() or not (environments[PAIR_KEYS] > 0).all().all():
        raise RunError("Invalid observed price pairs.")
    print(f"Corrected observed store-weeks: {len(menus):,}; valid pairs: {int(exact.source_pairs.sum()):,}; "
          f"representative environments: {len(environments):,}.", flush=True)
    write_json(args.output / "manifest.json", dict(
        code_revision=args.code_revision, fitted_inputs_sha256=inputs, corrected_mapping_sha256=mapping_hash,
        novelty_measure=measure, demand_run=args.fit_dir.name,
        current_calibration=vars(demand), focal_flavor=args.focal_flavor,
        **history_manifest,
        source_sha256={str(path.relative_to(ROOT)): fingerprint(path) for path in (
            Path(__file__).resolve(), Path(pricing.__file__).resolve(),
            Path(__file__).with_name("simulated_discount_outputs.py"), Path(__file__).with_name("run_corrected_pricing.sh"),
            draft / "appendix/build_corrected_draft_exhibits.py", draft / "appendix/build_observed_discount_results.py")},
        central_mass=.90, points_per_quintile=POINTS, discount_bounds=[0., CAP],
        representative_limit=args.price_environments, representative_count=len(environments),
        environment_selection="existing empirical pair rank midpoints",
        period_one_objective="persistent-type expected profit before averaging over fixed type weights",
        mixture_continuation=False,
        welfare_transition="persistent-type first-period probabilities", learning=False,
        optimizer=dict(grid=GRID, absolute_price_tolerance=TOL),
    ))
    status["phase"] = "solve and validate corrected pricing"
    policy, welfare, diagnostics = solve(environments, demand)
    report, terminal, firm = validate(environments, demand, policy, welfare, diagnostics,
                                      solve(environments, demand, tighter=True), args.price_environments)
    write_json(args.output / "validation.json", report)
    server_only = args.output / "server_only"
    server_only.mkdir(mode=0o700, exist_ok=True)
    terminal.to_csv(server_only / "terminal_policy.csv", index=False)
    firm.to_csv(server_only / "period_one_firm_objective.csv", index=False)
    status["phase"] = "render exhibits and compare calibrations"
    settings = SimpleNamespace(points_per_quintile=POINTS, max_discount=CAP,
                               price_environments=args.price_environments,
                               tolerance=TOL, grid_points=GRID, mixture_continuation=False)
    write_results(args.output, menus, counts, exact, environments, method, policy, welfare, diagnostics,
                  demand, True, settings, percentage_plots_only=True, focal_flavor=args.focal_flavor,
                  report_offered_prices=args.price_environments == LIMIT)
    write_exhibits(args.output, demand, focal_flavor=args.focal_flavor)
    if replay_history:
        reproduced, historical = compare(
            args.output, earlier, demand, old_environments, environments, welfare,
            archived_history=archived_history,
        )
        report["job_50741877_reproduced"] = write_objective_comparison(
            args.output, demand, historical, (policy, welfare, diagnostics),
        )
        if not report["job_50741877_reproduced"]:
            report["failures"].append("The historical replay does not match job 50741877.")
            report["passed"] = False
        if not reproduced:
            report["failures"].append("The original pricing run's published welfare statistics were not reproduced. "
                                      "The comparison scenarios use reconstructed earlier inputs; see previous_run_reproduction.csv.")
            report["passed"] = False
    write_json(args.output / "validation.json", report)
    if not report["passed"]:
        raise RunError("Pricing validation failed. See validation.json for the cause and diagnostics.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit_dir", "reference", "prior_fit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--focal-flavor", choices=("plain", "berry"), default="plain")
    parser.add_argument("--price-environments", type=int, default=LIMIT)
    args = parser.parse_args()
    if args.price_environments < 1:
        parser.error("--price-environments must be positive")
    status = dict(status="running", phase="verify server paths")
    try:
        require_server()
        for path in (args.fit_dir, args.reference, args.output):
            require_data_path(path)
        if args.focal_flavor == "plain" and args.price_environments == LIMIT:
            require_data_path(args.prior_fit)
        args.output.mkdir(exist_ok=False, mode=0o700)
    except (OSError, ValueError) as error:
        print(f"Pricing preflight failed: {error}", flush=True)
        return 1
    write_json(args.output / "execution_status.json", status)
    print(f"Pricing output: {args.output}", flush=True)
    try:
        run(args, status)
    except Exception as error:
        detail = str(error) if isinstance(error, RunError) else type(error).__name__
        status.update(status="failed", detail=detail)
    else:
        status.update(status="complete", phase="finished")
    write_json(args.output / "execution_status.json", status)
    print(f"{status['status']}: {args.output / 'execution_status.json'}", flush=True)
    return 0 if status["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
