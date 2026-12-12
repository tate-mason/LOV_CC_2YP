"""Build an appendix from saved plain-yogurt policies on Sapelo."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

PRICING_SOURCE = (
    Path(__file__).resolve().parents[3]
    / "final_draft/writeup/draft_1118/simulated_discount_pricing"
)
sys.path.insert(0, str(PRICING_SOURCE))
import empirical_simulated_discount_pricing as pricing
from server_data_policy import SERVER_ROOT, require_data_path, require_server

JOB = "novelty_corrected_pricing_50743601"
TOL = 1e-8
NEAR_ZERO = 0.01
REGIMES = ("common", "targeted")
METRICS = ("consumer_surplus", "profit", "total_welfare")
LABELS = {"j": "Initially inside", "0": "Initially outside", "both": "Both histories"}
TITLES = {"consumer_surplus": "Consumer surplus", "profit": "Firm profit",
          "total_welfare": "Total welfare"}
PARTS = ("period1", "expected_period2", "total")
# The plain-only revision b2b4992 predates the flavor field and server_only layout.
# The later berry-support revision changes input preparation, while the node
# builder, utilities, policy evaluator, and welfare summary are identical.
PLAIN_ONLY_SOURCE = "45896e615a7d7a2bed8ca3f704dd49e300e7380c5f425bca43bac3c078ac935f"
FLAVOR_AWARE_SOURCE = "0fefb899c85d373ffb2968774623dc78be438585973d0590d7404a9064262e7a"


class Checks:
    def __init__(self):
        self.results = {}

    def compare(self, name, actual, expected, tolerance=TOL, *, publish=False):
        actual, expected = np.broadcast_arrays(
            np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        )
        same = np.isclose(actual, expected, atol=tolerance, rtol=0, equal_nan=True)
        finite = np.isfinite(actual) & np.isfinite(expected)
        errors = np.full(actual.shape, np.nan)
        np.subtract(actual, expected, out=errors, where=finite)
        errors = np.abs(errors)
        result = dict(
            passed=bool(same.all()), comparisons=actual.size,
            failures=int((~same).sum()), tolerance=tolerance,
            max_abs_error=float(np.nanmax(errors)) if finite.any() else None,
        )
        if publish and not result["passed"]:
            result["discrepancies"] = [
                dict(index=index.tolist(), calculated=number(actual[tuple(index)]),
                     saved=number(expected[tuple(index)]))
                for index in np.argwhere(~same)
            ]
        self.results[name] = result


def number(value):
    return float(value) if np.isfinite(value) else None


def read_csv(path, **kwargs):
    require_data_path(path)
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def read_text(path):
    require_data_path(path)
    return path.read_text()


def load_job(job, checks):
    manifest = json.loads(read_text(job / "manifest.json"))
    if job.name != JOB and manifest.get("novelty_measure") != "last_purchase_share":
        raise ValueError("Expected a last-purchase demand calibration.")
    status = json.loads(read_text(job / "execution_status.json"))
    validation = json.loads(read_text(job / "validation.json"))
    if status["status"] != "complete" or not validation["passed"]:
        raise ValueError("The saved pricing job must have completed and passed validation.")
    source = Path(pricing.__file__).resolve()
    source_key = str(source.relative_to(pricing.ROOT))
    saved_hash = manifest["source_sha256"][source_key]
    local_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    plain_only = saved_hash == PLAIN_ONLY_SOURCE
    flavor = manifest.get("focal_flavor", "plain" if plain_only else None)
    if flavor != "plain" or manifest["central_mass"] != .90:
        raise ValueError("Unexpected focal flavor or retained population.")
    if manifest["learning"] or manifest["mixture_continuation"]:
        raise ValueError("Unexpected pricing setup.")
    if local_hash != saved_hash and not (plain_only and local_hash == FLAVOR_AWARE_SOURCE):
        raise ValueError("Pricing module differs from the saved job's source fingerprint.")
    checks.results["pricing source provenance"] = dict(
        passed=True, saved_sha256=saved_hash, checkout_sha256=local_hash,
        exact_source_match=local_hash == saved_hash,
    )
    demand = pricing.Demand(**manifest["current_calibration"])
    if demand.q_after_yogurt != 0 or not demand.switching_to_outside or demand.alpha >= 0:
        raise ValueError("Unexpected symmetric switching calibration.")
    population = pricing.build_trimmed_empirical_population(demand, manifest["points_per_quintile"])
    server = job if plain_only else job / "server_only"
    policy_file = ("optimal_offered_prices.csv" if plain_only
                   else "optimal_offered_prices_by_environment.csv")
    environment = read_csv(server / "price_environment_diagnostics.csv", usecols=[
        "environment_id", "weight", "represented_pairs", "source_pair_count",
        "baseline_period1", "baseline_period2",
        "targeted_minus_common_profit_initially_inside",
        "targeted_minus_common_profit_initially_outside",
    ]).set_index("environment_id", verify_integrity=True).sort_index()
    policy = read_csv(server / policy_file).set_index(
        ["environment_id", "regime", "quintile", "decision"], verify_integrity=True
    )
    groups = [("common", "ALL"), *(("targeted", f"Q{q}") for q in range(1, 6))]
    expected = pd.MultiIndex.from_tuples([
        (env, regime, q, decision) for env in environment.index for regime, q in groups
        for decision in pricing.DECISIONS
    ], names=policy.index.names)
    if set(policy.index) != set(expected) or environment.empty:
        raise ValueError("Saved policies must cover all environments, regimes, and decisions.")
    policy = policy.loc[expected]
    aligned = environment.loc[policy.index.get_level_values("environment_id")]
    periods = policy.index.get_level_values("decision").isin(pricing.DECISIONS[:2])
    checks.compare("policy environment weights", policy.environment_weight, aligned.weight)
    checks.compare("saved baseline prices in both regimes", policy.baseline_price,
                   np.where(periods, aligned.baseline_period1, aligned.baseline_period2))
    checks.compare("environment weights from represented pair counts", environment.weight,
                   environment.represented_pairs / environment.source_pair_count)
    checks.compare("environment weights sum to one", environment.weight.sum(), 1.)
    if not (np.isfinite(policy.offered_price).all() and (policy.offered_price >= 0).all()
            and np.isfinite(environment.weight).all() and (environment.weight > 0).all()):
        raise ValueError("Invalid saved prices or environment weights.")
    gamma, quintile, weights = population
    checks.compare("population quintile masses", np.bincount(quintile, weights)[1:], .2)
    checks.compare("population node count by quintile", np.bincount(quintile)[1:],
                   manifest["points_per_quintile"], tolerance=0)
    return demand, population, environment, policy


def components(prices, history, gamma, demand):
    first = prices[pricing.HISTORIES.index(history)]
    inside, outside = prices[2:]
    s = pricing.share(first, history, gamma, demand)
    cs1 = pricing.surplus(first, history, gamma, demand)
    csj = pricing.surplus(inside, "j", gamma, demand)
    cs0 = pricing.surplus(outside, "0", gamma, demand)
    # The corrected evaluator defines profit as revenue, with zero marginal cost.
    pi1 = s * first
    pi2 = (s * pricing.share(inside, "j", gamma, demand) * inside
           + (1 - s) * pricing.share(outside, "0", gamma, demand) * outside)
    return s, cs1, csj, cs0, pi1, pi2


def evaluate(demand, population, environment, policy, checks):
    gamma, quintile, weights = population
    period_rows, welfare_rows, diagnostic_rows = [], [], []
    differences, continuation_errors, negative_counts, negative_errors = [], [], [], []
    negative_sign_mismatches = 0
    for env_id, env in environment.iterrows():
        for q in range(1, 6):
            mask = quintile == q
            nodes, node_weights = gamma[mask], weights[mask]
            label = f"Q{q}"

            def mean(values):
                return float(np.average(values, weights=node_weights))

            for history in pricing.HISTORIES:
                key = dict(environment_id=env_id, environment_weight=env.weight,
                           history=history, quintile=label)
                row = dict(key)
                node_results = {}
                for regime in REGIMES:
                    group = "ALL" if regime == "common" else label
                    prices = policy.loc[(env_id, regime, group), "offered_price"].to_numpy()
                    s, cs1, csj, cs0, pi1, pi2 = components(prices, history, nodes, demand)
                    cs2 = s * csj + (1 - s) * cs0
                    reference_j = np.logaddexp(demand.beta + demand.alpha * prices[2], nodes) / abs(demand.alpha)
                    reference_0 = np.logaddexp(demand.beta + demand.alpha * prices[3] + nodes, 0.) / abs(demand.alpha)
                    reference_2 = s * reference_j + (1 - s) * reference_0
                    for actual, reference in ((csj, reference_j), (cs0, reference_0), (cs2, reference_2)):
                        negative = (actual < 0) | (reference < 0)
                        negative_errors.extend(actual[negative] - reference[negative])
                        negative_sign_mismatches += np.count_nonzero((actual < 0) != (reference < 0))
                    saved_evaluator = pricing.evaluate_policy(
                        nodes, node_weights, demand, history,
                        {d: (p,) for d, p in zip(pricing.DECISIONS, prices)},
                    )
                    values = dict(consumer_surplus=mean(cs1) + mean(cs2),
                                  profit=mean(pi1) + mean(pi2),
                                  total_welfare=mean(cs1 + cs2 + pi1 + pi2))
                    differences.append([values[m] - saved_evaluator[m] for m in METRICS])
                    for metric, p1, p2 in (("consumer_surplus", cs1, cs2), ("profit", pi1, pi2)):
                        period_rows.append(dict(key, metric=metric, regime=regime,
                                                period1=mean(p1), expected_period2=mean(p2),
                                                total=values[metric]))
                    row.update({f"{regime}_{m}": value for m, value in values.items()})
                    row[f"{regime}_revenue"] = values["profit"]
                    node_results[regime] = s, csj, cs0, cs2
                    negative_counts.append(dict(
                        regime=regime, conditional_inside=int(np.count_nonzero(csj < 0)),
                        conditional_outside=int(np.count_nonzero(cs0 < 0)),
                        expected=int(np.count_nonzero(cs2 < 0)),
                    ))
                welfare_rows.append(row)
                if history == "0" and q == 1:
                    sc, jc, oc, c2 = node_results["common"]
                    st, jt, ot, t2 = node_results["targeted"]
                    effects = dict(
                        conditional_inside=sc * (jt - jc),
                        conditional_outside=(1 - sc) * (ot - oc),
                        probability_inside=(st - sc) * jt,
                        probability_outside=(sc - st) * ot,
                    )
                    continuation_errors.extend(sum(effects.values()) - (t2 - c2))
                    diagnostic_rows.append(dict(
                        key, common_purchase_probability=mean(sc),
                        targeted_purchase_probability=mean(st),
                        common_conditional_cs_inside=mean(jc),
                        common_conditional_cs_outside=mean(oc),
                        targeted_conditional_cs_inside=mean(jt),
                        targeted_conditional_cs_outside=mean(ot),
                        common_expected_cs2=mean(c2), targeted_expected_cs2=mean(t2),
                        **{name: mean(value) for name, value in effects.items()},
                    ))
    errors = np.asarray(differences)
    for index, metric in enumerate(METRICS):
        checks.compare(f"period reconstruction vs original evaluator: {metric}", errors[:, index], 0)
    checks.compare("outside Q1 continuation identity at every node", continuation_errors, 0)
    checks.compare("negative continuation surplus vs symmetric utility logsum", negative_errors, 0)
    checks.compare("continuation surplus sign mismatches", negative_sign_mismatches, 0, tolerance=0)
    negative = pd.DataFrame(negative_counts).groupby("regime").sum().to_dict("index")
    return pd.DataFrame(period_rows), pd.DataFrame(welfare_rows), pd.DataFrame(diagnostic_rows), negative


def weighted(frame, columns, groups):
    if groups:
        return frame.groupby(groups, sort=False)[columns].agg(
            lambda x: np.average(x, weights=frame.loc[x.index, "environment_weight"])
        ).reset_index()
    return {c: np.average(frame[c], weights=frame.environment_weight) for c in columns}


def summarize(job, period, welfare, environment, checks):
    summaries = []
    for name, groups in (
        ("welfare_by_quintile", ["history", "quintile"]),
        ("welfare_by_initial_state", ["history"]),
        ("aggregate_welfare", []),
    ):
        summary = pricing.welfare_summary(welfare, groups)
        original = read_csv(job / f"{name}.csv", dtype={"history": str}, na_values=["undefined"])
        if groups:
            original = original.set_index(groups, verify_integrity=True)
            key = summary.set_index(groups, verify_integrity=True)
            if set(original.index) != set(key.index):
                raise ValueError(f"Saved row keys differ in {name}.")
            original = original.loc[key.index]
        if len(original) != len(summary):
            raise ValueError(f"Saved row count differs in {name}.")
        for col in summary.columns.difference(groups):
            checks.compare(f"{name}: {col}", summary[col], original[col], publish=True)
        for regime in REGIMES:
            checks.compare(f"{name}: {regime} CS plus profit",
                           summary[f"{regime}_consumer_surplus"] + summary[f"{regime}_profit"],
                           summary[f"{regime}_total_welfare"], publish=True)
        summaries.append(summary.assign(
            quintile=summary["quintile"] if "quintile" in groups else "All",
            history=summary["history"] if "history" in groups else "both",
        ))
    by_env = pricing.welfare_summary(welfare, ["environment_id", "history"]).pivot(
        index="environment_id", columns="history", values="dollar_change_profit"
    ).loc[environment.index]
    for history, suffix in (("j", "inside"), ("0", "outside")):
        checks.compare(f"saved per-environment profit change: {suffix}", by_env[history],
                       environment[f"targeted_minus_common_profit_initially_{suffix}"])

    frame = weighted(period, list(PARTS), ["history", "quintile", "metric", "regime"])
    frame = frame.pivot(index=["history", "quintile", "metric"], columns="regime", values=list(PARTS))
    frame.columns = [f"{regime}_{part}" for part, regime in frame.columns]
    for part in PARTS:
        frame[f"delta_{part}"] = frame[f"targeted_{part}"] - frame[f"common_{part}"]
    frame = frame.reset_index()
    for regime in (*REGIMES, "delta"):
        checks.compare(f"appendix period totals: {regime}",
                       frame[f"{regime}_period1"] + frame[f"{regime}_expected_period2"],
                       frame[f"{regime}_total"], publish=True)
    group_summary = summaries[0].set_index(["history", "quintile"])
    for metric in METRICS[:2]:
        rows = frame[frame.metric == metric].set_index(["history", "quintile"])
        reference = group_summary.loc[rows.index]
        for regime in REGIMES:
            checks.compare(f"appendix {metric} {regime} vs welfare summary",
                           rows[f"{regime}_total"], reference[f"{regime}_{metric}"], publish=True)
        checks.compare(f"appendix {metric} change vs welfare summary",
                       rows.delta_total, reference[f"dollar_change_{metric}"], publish=True)
    return frame, pd.concat(summaries, ignore_index=True)


def verify_table5(path, welfare, checks):
    """Compare the corrected exhibit at its printed precision."""
    table = read_text(path)
    for history, label in LABELS.items():
        match = re.search(r"^\s*" + label + r"\s*&([^\n]+)", table, flags=re.M)
        if not match:
            raise ValueError(f"Missing {label} row in the corrected Table 5 exhibit.")
        cells = match.group(1).split(r"\\", 1)[0].split("&")
        prefixes = ("pct_change",) if len(cells) == 3 else ("dollar_change", "pct_change")
        columns = [f"{prefix}_{metric}" for metric in METRICS for prefix in prefixes]
        if len(cells) != len(columns):
            raise ValueError("Unrecognized corrected Table 5 layout.")
        row = welfare[(welfare.history == history) & (welfare.quintile == "All")].iloc[0]
        for cell, column in zip(cells, columns):
            raw = cell.strip().replace(r"\%", "")
            if raw in ("--", "Undefined"):
                printed, rounded = np.nan, row[column]
            else:
                printed = float(raw)
                places = len(raw.partition(".")[2])
                rounded = float(f"{row[column]:.{places}f}")
            checks.compare(f"Table 5 displayed {history}: {column}",
                           [rounded], [printed], tolerance=0, publish=True)


def finish_diagnostic(diagnostic, period, checks):
    columns = diagnostic.columns.difference(
        ["environment_id", "environment_weight", "history", "quintile"], sort=False
    )
    row = weighted(diagnostic, columns, [])
    row["delta_purchase_probability"] = (
        row["targeted_purchase_probability"] - row["common_purchase_probability"]
    )
    row["conditional_effect"] = row["conditional_inside"] + row["conditional_outside"]
    row["probability_effect"] = row["probability_inside"] + row["probability_outside"]
    row["delta_expected_cs2"] = row["targeted_expected_cs2"] - row["common_expected_cs2"]
    cs = period[(period.history == "0") & (period.quintile == "Q1")
                & (period.metric == "consumer_surplus")].iloc[0]
    row["delta_cs1"] = cs.delta_period1
    row["delta_total_cs"] = cs.delta_total
    checks.compare("outside Q1 aggregate continuation attribution",
                   [row["conditional_effect"] + row["probability_effect"]],
                   [row["delta_expected_cs2"]], publish=True)
    for regime in (*REGIMES, "delta"):
        checks.compare(f"outside Q1 continuation vs period table: {regime}",
                       [row[f"{regime}_expected_cs2"]], [cs[f"{regime}_expected_period2"]],
                       publish=True)
    return dict(history="0", quintile="Q1",
                convention="Common transition weights for conditional effects; targeted conditional surplus for probability effects",
                **row)


def render_table(label, caption, layout, headings, body, note):
    rows = [" & ".join(row) + r" \\" for row in body]
    lines = [
        r"\begin{table}[htbp]", r"\centering\small", r"\caption{" + caption + "}",
        r"\label{tab:" + label.replace("_", "-") + "}",
        r"\begin{tabular}{" + layout + "}", r"\toprule",
        " & ".join(headings) + r" \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
        r"{\footnotesize\raggedright\textit{Note.} " + note + r"\par}",
        r"\end{table}", "",
    ]
    return "\n".join(lines)


def dollars(value, *, change=False):
    return f"{value:+.6f}" if change else f"{value:.6f}"


NOTE = (
    r"Plain-yogurt pricing over two modeled shopping periods. "
    r"Inside denotes a previous plain-yogurt purchase and outside denotes no previous "
    r"inside purchase. Both policies condition on history, and targeted pricing also "
    r"conditions on switching quintile. Dollar amounts are per modeled consumer. "
    r"$\Delta$ is targeted minus common."
)


def write_period_tables(output, period):
    for metric, stem, title in (
        ("consumer_surplus", "appendix_cs_by_period", "Consumer Surplus by Pricing Period"),
        ("profit", "appendix_profit_by_period", "Firm Profit by Pricing Period"),
    ):
        rows = period[period.metric == metric].drop(columns="metric")
        rows.to_csv(output / f"{stem}.csv", index=False)
        body = [[LABELS[r.history], r.quintile,
                 *(dollars(getattr(r, f"delta_{c}"), change=True) for c in PARTS)]
                for r in rows.itertuples(index=False)]
        note = (NOTE + " Period-two outcomes use each policy's type-specific "
                "period-one purchase probabilities. The companion CSV gives regime levels.")
        if metric == "profit":
            note += " Marginal cost is zero."
        (output / f"{stem}.tex").write_text(render_table(
            stem, title, "llrrr", ["Initial history", "Quintile", r"$\Delta$ Period 1",
            r"$\Delta$ Expected period 2", r"$\Delta$ Two-period total"], body, note,
        ))


def write_welfare_tables(output, welfare):
    rows, body = [], []
    for metric in METRICS:
        for r in welfare.itertuples(index=False):
            common = getattr(r, f"common_{metric}")
            targeted = getattr(r, f"targeted_{metric}")
            change = getattr(r, f"dollar_change_{metric}")
            pct = getattr(r, f"pct_change_{metric}")
            negative = common < 0
            near = abs(common) < NEAR_ZERO
            rows.append(dict(history=r.history, quintile=r.quintile, metric=metric,
                             common=common, targeted=targeted, dollar_change=change,
                             percent_change=pct, baseline_negative=negative,
                             baseline_near_zero=near, baseline_zero=common == 0))
            flag = (r"$^{\dagger}$" if negative else "") + (r"$^{\ddagger}$" if near else "")
            percent = "--" if pd.isna(pct) else f"{pct:+.2f}"
            body.append([LABELS[r.history], r.quintile, dollars(common), dollars(targeted),
                         dollars(change, change=True), percent + flag])
    pd.DataFrame(rows).to_csv(
        output / "appendix_welfare_dollar_levels.csv", index=False, na_rep="undefined"
    )
    # One table split into compact panels so each panel fits on one page.
    note = (NOTE + r" The All rows give quintiles equal weight. Both histories gives "
            r"each history equal weight. Percent changes are $100\Delta/|\mathrm{Common}|$ "
            r"and are undefined at zero. $^{\dagger}$ Negative common baseline. "
            r"$^{\ddagger}$ Absolute common baseline below \$0.01. Small absolute "
            r"baselines can produce large percentage changes for small dollar changes.")
    parts = []
    for i, metric in enumerate(METRICS):
        n = len(welfare)
        parts.append(render_table(
            f"appendix_welfare_dollar_levels_{metric}",
            f"{TITLES[metric]} under Common and Targeted Pricing", "llrrrr",
            ["Initial history", "Quintile", "Common", "Targeted", r"$\Delta$ Dollars",
             r"$\Delta$ (\%)"], body[i * n:(i + 1) * n], note,
        ))
    (output / "appendix_welfare_dollar_levels.tex").write_text("\n".join(parts))


def write_diagnostic(output, diagnostic):
    pd.DataFrame([diagnostic]).to_csv(output / "outside_q1_cs_decomposition.csv", index=False)
    items = [
        ("Common period-one purchase probability", "common_purchase_probability"),
        ("Targeted period-one purchase probability", "targeted_purchase_probability"),
        ("Common expected period-two surplus", "common_expected_cs2"),
        ("Targeted expected period-two surplus", "targeted_expected_cs2"),
        ("Conditional surplus effect after inside", "conditional_inside"),
        ("Conditional surplus effect after outside", "conditional_outside"),
        ("Transition probability effect after inside", "probability_inside"),
        ("Transition probability effect after outside", "probability_outside"),
        ("Change in expected period-two surplus", "delta_expected_cs2"),
        ("Change in period-one surplus", "delta_cs1"),
        ("Change in two-period surplus", "delta_total_cs"),
    ]
    (output / "outside_q1_cs_decomposition.tex").write_text(render_table(
        "outside_q1_cs_decomposition",
        "Consumer Surplus for Initially Outside Q1", "lr", ["Outcome or effect", "Estimate"],
        [[label, dollars(diagnostic[key])] for label, key in items],
        NOTE + " Probabilities are fractions. At each type and price environment, "
        "conditional-surplus effects use common transition probabilities, and "
        "transition effects use targeted conditional surplus.",
    ))


def contributions(welfare, checks):
    groups = welfare[welfare.quintile != "All"]
    columns = [f"dollar_change_{m}" for m in METRICS]
    # Each history-by-quintile cell has population mass 1/10.
    result = groups.groupby("quintile")[columns].sum() / 10
    pooled = welfare[welfare.history == "both"].iloc[0]
    checks.compare("pooled quintile contributions sum to total", result.sum(), pooled[columns],
                   publish=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, default=SERVER_ROOT / JOB)
    parser.add_argument("--output-dir", type=Path, default=SERVER_ROOT / "appendix_welfare_50743601_v1")
    parser.add_argument("--table5", type=Path,
                        help="Corrected Table 5 TeX under the server data root (default: job exhibit).")
    args = parser.parse_args()
    require_server()
    job = args.job_dir.resolve()
    output = args.output_dir.resolve()
    for path in (job, output):
        require_data_path(path)
    refit = re.fullmatch(r"novelty_last_purchase_pricing_([0-9]+)", job.name)
    if (job.name != JOB and not refit) or output.is_relative_to(job) or output.exists():
        parser.error("Use the archived or last-purchase pricing directory and a new output directory outside it.")
    checks = Checks()
    demand, population, env, policy = load_job(job, checks)
    periods, welfare, diagnostic, negative = evaluate(demand, population, env, policy, checks)
    periods, welfare = summarize(job, periods, welfare, env, checks)
    diagnostic = finish_diagnostic(diagnostic, periods, checks)
    quintiles = contributions(welfare, checks)
    try:
        verify_table5(args.table5 or job / "discount-summary.tex", welfare, checks)
    except (OSError, ValueError) as error:
        checks.results["Table 5 exhibit"] = dict(passed=False, detail=str(error))

    passed = all(check["passed"] for check in checks.results.values())
    output.mkdir(mode=0o700, exist_ok=False)
    report = dict(job_id=int(refit[1]) if refit else 50743601, passed=passed, absolute_tolerance=TOL,
                  table5=(args.table5 or job / "discount-summary.tex").name,
                  environments=len(env), nodes_per_quintile=len(population[0]) // 5,
                  negative_surplus_counts_across_evaluations=negative, checks=checks.results)
    (output / "reconciliation.json").write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        failures = [name for name, check in checks.results.items() if not check["passed"]]
        print(f"Reconciliation failed in {len(failures)} check(s). See {output / 'reconciliation.json'}.")
        return 1
    write_period_tables(output, periods)
    write_welfare_tables(output, welfare)
    write_diagnostic(output, diagnostic)
    quintiles.to_csv(output / "quintile_aggregate_contributions.csv")
    print(f"All {len(checks.results)} checks passed. Appendix packet: {output}")
    print("Initially outside Q1 (targeted minus common, dollars per consumer):")
    for key in ("delta_cs1", "conditional_effect", "probability_effect",
                "delta_expected_cs2", "delta_total_cs"):
        print(f"  {key}: {diagnostic[key]:+.8f}")
    print(f"  Period-one purchase probability: {diagnostic['common_purchase_probability']:.8f}"
          f" to {diagnostic['targeted_purchase_probability']:.8f}")
    print("Quintile contributions to the pooled change (dollars per modeled consumer):")
    print(quintiles.to_string(float_format=lambda value: f"{value:+.8f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
