# Reproducing the pricing appendix

## Manuscript and exhibit provenance

The active manuscript is [mason_draft.tex](mason_draft.tex) in this directory. It includes [supply_derivations.tex](appendix/supply_derivations.tex) and [pricing_robustness.tex](appendix/pricing_robustness.tex). The superseded derivations are preserved verbatim in [supply_derivations_prior.tex](appendix/supply_derivations_prior.tex).

- The single-type theoretical prices and price-ratio PDFs in `assets/current` depict free prices. The computational counterparts are `Code/final_simple/supply/supply_simulation.py` and `Code/final_draft/supply_code/make_comparative_static_figures.py`. The precise rendering steps for the archived price and ratio PDFs are unverified. The corrected conditional-profit figure is produced by this appendix's `theory_pricing.py`, using nonnegative prices, \(\beta=2,\ \alpha=-1,\ c=0\) and the same path at \(\gamma=0\) as its baseline.
- The two prices PDFs in `assets/pricing_comparison` are byte-identical to the theory and plain PDFs produced by `Code/final_simple/supply/build_advisor_packet.py` in `trimmed_flavor_gamma/advisor_assets`. The two welfare PDFs match the corresponding outputs of `Code/final_simple/supply/build_zero_outside_packet.py` in `trimmed_flavor_gamma/zero_outside/assets`. The welfare script reevaluates saved nonnegative free-price policies with zero deterministic outside utility. These are simulated quintile populations, with fitted parameters for plain. The readable `dumbed_down_code/theory_pricing_simulation.py` and `empirical_pricing_plain_vs_all.py` illustrate those free-price mechanisms and are distinct from the observed-price implementation.
- The new exhibits use the household-window and policy evaluation code in `Code/final_simple/server/empirical_observed_discount_pricing.py`. Its original invocation keeps the plain, central 90%, full discount-cap defaults. The robustness runner uses its shared loaders, type posterior, welfare and optimizer with the choices below.

## Build and run

From this manuscript directory, use a Python environment with NumPy, pandas, SciPy and Matplotlib. LaTeX requires LuaLaTeX and the manuscript's existing font setup.

```bash
python3 -B appendix/test_appendix.py
python3 -B appendix/theory_pricing.py --output /path/to/new/theory_outputs
build_dir=$(mktemp -d /tmp/pricing-appendix.XXXXXX)
mkdir "$build_dir/tex-cache"
export TEXMFCACHE="$build_dir/tex-cache"
cp mason_draft.bbl "$build_dir/"
lualatex -interaction=nonstopmode -halt-on-error -output-directory="$build_dir" mason_draft.tex
lualatex -interaction=nonstopmode -halt-on-error -output-directory="$build_dir" mason_draft.tex
```

For empirical results, use the **research server**. From the server checkout, pass the completed price-controlled novelty-only estimation directory to Slurm:

```bash
sbatch Code/final_draft/writeup/draft_1118/appendix/run_pricing_robustness.sh "$CONTROLLED_NOVELTY_ONLY_FIT_DIR"
```

The directory must contain `fit.json` and `point_estimates.csv` for a converged three-flavor `novelty_only` fit with the observed-panel calendar. The runner reads the sample, flavor-reference and full shopping panel paths from that fit. It reconstructs the weekly panel and price-control residuals in server memory and checks the fitted observation and household counts. No weekly CSV is needed or exported. The job writes aggregate results into `appendix_robustness_<job_id>` inside the fit directory. Its log is `/scratch/dtm63837/Kilts_Panel/pricing_robustness_<job_id>.log`.

To run directly within a research-server allocation or change a scenario:

```bash
runner=Code/final_draft/writeup/draft_1118/appendix/robustness_pricing.py
python3 -B "$runner" --fit-dir "$CONTROLLED_NOVELTY_ONLY_FIT_DIR" --output "$NEW_SERVER_OUTPUT" --all
python3 -B "$runner" --fit-dir "$CONTROLLED_NOVELTY_ONLY_FIT_DIR" --output "$ANOTHER_NEW_SERVER_OUTPUT" \
  --focal berry --alpha median --dispersion 1.5 --retained-mass .80 --cap .40
```

`--alpha` accepts `mean`, `median`, or a negative coefficient. The other relevant tuning flags are `--gamma-points`, `--alpha-points`, `--min-training-weeks`, `--max-training-weeks`, and `--max-households`. Use the default full sample for the manuscript.

After checking the run, copy the aggregate output files into a new `assets/appendix_robustness/` directory in the manuscript folder and rebuild. Keep each numbered server output directory for reproducibility. The appendix includes the exhibits when `assets/appendix_robustness/appendix_exhibits.tex` exists.

## Definitions and output files

The observed-price baseline uses plain yogurt, the fitted mean alpha, the fitted gamma dispersion, the central 90% of gamma and the full 0–100% discount range. Alpha is \(-\exp(\mu+\sigma^2/2)\) at the mean or \(-\exp(\mu)\) at the median. Switching type is inferred from the three-flavor pre-policy likelihood using the original lognormal distribution for alpha. Only the pricing coefficient changes for the alpha sensitivity. Dispersion and trimming recompute the posterior and quintile assignment, with five equal-mass bins inside the retained gamma range. The default posterior uses five gamma nodes per quintile and five alpha nodes. The suite also doubles both grids and compares three versus two optimizer starts.

The full suite uses a common cohort and window across focal flavors. A household needs six to sixteen training observations and two evaluation weeks. The last training week and both evaluation weeks are consecutive calendar weeks, as in the downloaded exercise. Positive prices for all three alternatives are required in both evaluation weeks. A positive focal count defines inside history, including a basket with multiple flavors. For other, the omitted premium is zero and the intercept is the inside constant. The estimator averages distinct UPC quotes at store/week/flavor level, with market-level menu price fallback for eligible zero-purchase weeks. The other price represents a grouped alternative. The binary pricing utility collapses every nonfocal alternative to outside, and uses the chosen focal observed-panel price and residual. It is a stylized counterfactual with no experimental causal interpretation. The separate pooled-category likelihood is outside this exercise.

The common policy uses a fixed population prior over gamma nodes. The targeted policy uses fixed equal weights over the assigned quintile's nodes. Pre-policy household posteriors classify quintiles and weight outcomes under both policies. Discount schedules are jointly optimized over four history entries with no posterior updating during pricing. Counterfactual probabilities determine transitions, expected discounts, and welfare. The optimizer works within each cap and compares the objective to zero discounts. Zero marginal cost makes profit and revenue coincide. Every monetary percentage change uses the absolute common outcome as denominator. Empty history/quintile cells appear as gaps, and zero baselines are undefined.

- `alpha_sensitivity.{csv,pdf,png}`, `gamma_dispersion.{csv,pdf,png}`, and `focal_category.{csv,pdf,png}` contain each figure and its source data.
- `trimming_summary.csv` includes aggregate effects, gamma range and cap binding. `gamma_cutoffs.csv` includes all quintile boundaries and fitted-distribution percentiles.
- `discount_cap_summary.csv` reports the 20%, 40% and 100% cap checks. `focal_summary.csv` reports sample counts, common and targeted expected discounts, common and targeted dollar outcomes, and changes in dollars and percentages. The cap-binding share counts schedule entries equally over all fitted schedules in the scenario.
- `welfare_by_quintile.csv` and `aggregate_welfare.csv` are the full grouped and pooled outputs. `policy_discounts.csv` includes convergence flags, bounds and fitted versus zero-discount objectives. `window_audit.csv` contains aggregate eligibility counts.
- `numerical_stability.csv` reports changes in aggregate effects in percentage points when doubling quadrature nodes or omitting the last optimizer start. Differences greater than one percentage point are flagged. `run_settings.json` records run settings without server paths. `appendix_exhibits.tex` is the block of figures and tables for the manuscript.

## Implementation run log

- Replaced the appendix block with two LaTeX inputs, archived the original source, and linked the conditional-profit figure with the corrected percentage units. The benchmark plot uses 601 gamma values from −3 to 3 and a beta of 2, alpha of −1, and zero marginal cost.
- Tested both initial histories at five gamma values and two interior calibrations. Central differences with step \(10^{-5}\) matched the analytical derivatives within relative tolerance \(10^{-7}\) or absolute tolerance \(2\times10^{-8}\). Tested the binding zero-price case, fixed mixture first-order conditions, focal mappings, posterior timing, policy bounds, the no-discount comparison, and logsum and welfare accounting.
- Ran the full exhibit pipeline on in-memory synthetic fixtures and compiled its LaTeX. The deliberately coarse synthetic grid flagged a 1.43 percentage point change in consumer surplus on doubling the nodes. The restart check found zero aggregate differences in that fixture. Neither result describes the fitted sample.
- Compiled the manuscript with LuaLaTeX. Four existing bibliography keys are unresolved in the main text (McAlister, Givon, Nevo and Train). The appendix references resolve.
- The controlled server fit and its panel were unavailable in the local workspace. The empirical appendix exhibits await that server run. No empirical figure or numeric finding was inserted.
