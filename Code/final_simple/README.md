# Readable research code

Start with the [current manuscript](../final_draft/writeup/draft_1118/mason_draft.pdf) and the following source map. The manuscript uses corrected three-flavor demand with a price control and a calibrated plain-yogurt pricing exercise. The observed-week yogurt participation experiment has its own specification and outputs.

| Step | Source |
|---|---|
| Map UPCs to plain, berry and other | [Classification rules](flavor_specs.py) and [mapping audit](../final_draft/writeup/draft_1118/flavor_mapping_audit.md) |
| Build the estimation sample and fit controlled novelty demand | [Corrected-fit runner](server/run_corrected_novelty.py), [weekly panel construction](demand/observed_weeks.py), [first stage](demand/estimation.py), [count-weighted household likelihood](experiments/demand_models.py) |
| Solve the manuscript's plain-yogurt calibration | [Pricing runner and validation](../final_draft/writeup/draft_1118/simulated_discount_pricing/recalibrate_corrected_pricing.py), [optimizer and persistent-type evaluation](../final_draft/writeup/draft_1118/simulated_discount_pricing/empirical_simulated_discount_pricing.py), [figure and table code](../final_draft/writeup/draft_1118/simulated_discount_pricing/simulated_discount_outputs.py) |
| Read the current outputs | [Demand estimates](../../novelty_corrected_mapping_controlled/demand-estimates.tex), [pricing manifest](../../novelty_corrected_pricing_50677609/manifest.json), [welfare table](../../novelty_corrected_pricing_50677609/discount-summary.tex), [numerical validation](../../novelty_corrected_pricing_50677609/validation.json), [manuscript appendix](../final_draft/writeup/draft_1118/appendix/observed_discount_results.tex) |
| Review the observed-week participation experiment | [Specification and outputs](server/CATEGORY_SWITCHING.md), [runner](server/run_category_switching.py), [binary likelihood](demand/category_switching.py), [constrained pricing](supply/category_pricing.py) |

The manuscript fit uses price-controlled, previous-share novelty with plain, berry and other flavor tastes. It uses 15,760 households. The estimate of mean price sensitivity is −3.5331, and the switching coefficient has mean −0.7366 and standard deviation 2.0328. The plain intercept used in the calibration is −0.8904.

The pricing calibration uses 34,852 direct store-week quotes and 4,957 seven-day, same-store pairs, represented by 100 weighted price environments. It evaluates both initial histories using the same population type distribution. The firm uses fixed mixture weights to choose prices from zero through the observed baseline, and welfare uses persistent-type transitions. Quintile targeting relative to common-discount pricing changes consumer surplus by +5.62% for the initially inside group and −3.64% for the initially outside group. With equal initial-history weights, consumer surplus rises 2.99%, profit 3.92%, and total welfare 3.48%.

The separate participation likelihood scores one binary yogurt outcome per observed shopping week, with no-yogurt weeks included and calendar gaps skipped. The first shopping week initializes history. Both common and separate flavor-price exercises use two subsequent endogenous choices, no habit stock, fixed empirical price and flavor tastes, and shared gamma. Both firms observe history, and the informed firm also observes the quintile. See the [server guide](server/README.md) for submission and recovery instructions.

## Read one calculation at a time

1. Start with [category price outcomes](supply/category_pricing.py). Read
   the dot product as price times probability, summed over flavors. Follow
   the two second-week branches and their first-week probability weights.
2. Open [the price solver](supply/quintile_theory.py) to see the firm solve
   both second-week prices before choosing the first price. The
   [bounded search](supply/pricing_model.py) first checks a grid of prices,
   then refines candidates near the peaks.
3. Read [the category likelihood](demand/category_switching.py) from one
   draw through the final average. Rows are weeks and columns are flavors.
   Look for the added singleton axis in the history term, the sum by
   household with NumPy's bincount, and the integration across draws.
4. Find [the fit loop](server/run_category_switching.py) and its call
   to SciPy's minimize. The objective returns the value to minimize and
   its gradient together. The quick fit starts the larger integration run.

## Earlier uncontrolled split-history and coupon workflow

Empirical reads and writes are research-server-only. `Code/privacy/server_data_policy.py` enforces that boundary; local path overrides cannot authorize empirical processing. Copy back only the job's allowlisted `RESULTS_ONLY` folder. Never copy raw panels, purchase histories, household tables, weekly inputs, data partitions, or logs.

The earlier two-specification pipeline uses **uncontrolled split-history demand** with the original novelty measure. Two flavor specifications run alongside each other, with separate outputs:

| Specification | Demand categories |
|---|---|
| `three` | other, berry, plain; original classification retained |
| `five` | other, berry, plain, other fruits, desserts |

`flavor_specs.py` defines category order and classification once for summaries and demand. In the expanded specification, dessert cues beat fruit cues; plain/unflavored keeps first priority. Strawberry cheesecake is dessert; peach is other fruit. Cherry moves from the original berry rule to other fruits only in `five`. Coffee/honey without other classification cues remains residual other.

## Restart after the completed data build

From the research-server checkout, after syncing source:

```bash
sbatch Code/final_simple/server/run_after_data.sh \
  /scratch/dtm63837/Kilts_Panel/rebuilds/run_ORIGINAL_JOB_ID
```

An optional second argument selects the descriptor reference. Otherwise the job prefers the original run's recovered reference CSV, then the configured Nielsen descriptor reference. It reuses `data/merged_panel.parquet` and the matched `data/yogurt_estimation_sample.parquet`; it does not repeat conversion, cleaning, merging, or matching.

For each specification it reruns **summaries → uncontrolled estimation → pricing**. Both fits finish before pricing begins. Plain and berry remain the flavor sellers in separate pricing counterfactuals; all selected demand categories remain in the model and basket histories.

New outputs live in `run_ORIGINAL_JOB_ID/after_data_NEW_JOB_ID/`. Only its `RESULTS_ONLY/` directory should be recovered. It has separate `three/` and `five/` results, cross-spec estimate/revenue comparison CSVs, and `run_status.json`. Existing fits/results are not replaced. Check status before interpreting results.

## Reading order

| File | Read it to understand |
|---|---|
| `flavor_specs.py` | Shared classification and ordered three/five category lists |
| `data/build_data.py` | Expensive raw-data build; skipped by the after-data job |
| `data/summaries.py` | Descriptive statistics and specification-specific labeled demand input |
| `demand/estimation.py` | Histories, likelihood, gradients, optimization, inference and WTP |
| `demand/regenerate_weekly_inputs.py` | Reconstruct matching weekly inputs from saved settings without reestimating demand |
| `demand/history_distributions.py` | Population distributions from saved estimates; no household input needed |
| `demand/plain_berry_pricing.py` | Earlier plain/berry comparison using the uncontrolled fit |
| `demand/split_pricing.py` | Shared persistent-type recovery and exact basket backward induction |
| `demand/gamma_calibration.py` | Auxiliary binary supply calibration and fixed-belief offers |
| `server/run_after_data.py` | Visible two-spec pipeline and aggregate comparison exports |
| `server/export_uncontrolled_pricing.py` | Allowed export filenames and fit provenance checks |
| `supply/` | Separate theoretical mechanism exercises |

The textbook is [Python 101](../final_draft/code_guides_pdf/python101_walkthrough.pdf). Its split-history workflow chapter and lessons 18–22 explain the revised code; source chapters cover every production Python module in `final_simple`. Historical `final_draft` listings remain labeled as earlier implementations.

## Economic specification

For flavor j, `N = 1 - last week's own-flavor share`, or zero when the preceding calendar purchase week is unavailable. `H` is the average of all prior observed purchase-week own-flavor shares, with zero for empty prehistory. Missing calendar weeks add no observations to its denominator. `--stock-measure decaying` or `cumulative` remain available for sensitivity runs and saved-fit reconstruction. Predictors precede current purchases. `N` measures novelty relative to last week's basket: binary for single-flavor baskets and gradual for mixed baskets. It does not promise a one-time bonus for mixed baskets. The rejected lagged-switch experiment is not selected by the current jobs.

Utility includes `gamma_i*N + phi_i*H + alpha_i*price` plus constants. Novelty and stock coefficients are independently estimated and unrestricted in sign. Positive stock means reinforcement; negative stock means satiation. Alpha is negative lognormal. A unit of history is a weekly package share, not an additional package. WTP for N refers to a full unit increase in N.

The archived after-data job sets `model=heterogeneous_history`, `capacity=7`, `no_price_control=True`, `novelty_measure=previous_share`, 128 draws, three optimizer starts, and Hessian inference. Ordinary estimator settings still support controlled and earlier-model sensitivity fits; label those outputs separately. `capacity=0` is conditional flavor demand and is not the participation model used by current pricing.

## Pricing and information are different comparisons

Coupons range from 0% to 100% in one-percentage-point steps; the revenue discount factor is 1 (no time discounting). Posterior mean types are treated as known by default. Low/high novelty quartiles get personalized coupons; the middle half stays at posted prices by design. Rival prices stay fixed. Exact state counts at capacity seven are 120 for three inside categories and 792 for five.

The primary exercise compares common pricing and personalized pricing. The separate binary type-information exercise chooses uninformed offers using fixed beliefs, but evaluates both informed and uninformed policies under the same persistent consumer types. `profit` retains the fixed-belief objective; `persistent_type_revenue` is the common evaluation, and `value_of_information` is its known-minus-uninformed difference.

A rejected auxiliary calibration does not invalidate completed coupon pricing. Read `information_calibration_status.json`: if calibration is unsupported, aggregate moment/optimizer diagnostics are exported and information-value figures are omitted. No substitute calibration is silently used. Demand/pricing failures remain failures.

## Other entry points

`server/run_split_pricing.sh EXISTING_REBUILD_RUN_DIR` reruns only pricing using a completed original-share uncontrolled fit. It regenerates matching server inputs and checks the saved likelihood. The after-data job is needed when summaries or grouping change.

`demand/split_pricing.py --flavor all` is a sensitivity launcher: all means every category in its saved fit, not a hardcoded three. The after-data job intentionally calls only plain and berry. `demand/pricing.py` is the earlier three-group combined-gamma berry model with delta=1 by default; it is not the new split-history workflow. `server/run_novelty_estimation.sh` is the unadopted lagged-novelty experiment, not the current job.

Each calculation file retains editable settings and explicit run steps. Command-line flags override settings for server submissions. Keep separate output directories for separate models; do not edit saved fit metadata to change specifications.

## Validation and rebuilding documentation

Local checks may test pure numerical kernels and source/policy behavior. Do not run the older empirical-I/O fixture suite locally merely because it is called synthetic. Use `python3 Code/privacy/check_policy.py` for the boundary check. Current pure three/five numerical checks are in `checks/check_flavor_specifications.py`; they use descriptor strings, aggregate count arrays, and theoretical price moments, without household panels or empirical I/O.

From `Code/`, rebuild the textbook with `python3 final_draft/build_python101.py`. This parses source text; it does not run research code. `--markdown-only` updates the readable source and coverage manifest without typesetting the PDF. See `checks/VALIDATION.md` for verification limits; passing numerical checks is not a completed empirical rerun.

Pricing figures and public policy tables use **Common pricing** and **Personalized pricing**. Price paths show only `p1 → E[p2]`. The posted-price policy remains an internal numerical diagnostic; public gains are relative to common pricing. `Code/pricing_presentation.py` supplies the shared presentation rules.
