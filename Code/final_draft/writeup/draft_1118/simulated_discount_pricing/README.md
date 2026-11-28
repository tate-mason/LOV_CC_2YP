# Simulated-path pricing with observed baseline prices

This is a stylized plain-versus-all calibration using estimated switching-preference heterogeneity. It extends the backward induction in the original empirical_pricing_plain_vs_all.py. The original exercise optimizes nonnegative dollar prices on a fixed grid. This exercise gives the firm a separate observed baseline price in each period and limits its choice to discounts from that price. It uses the original population construction and fixed-belief decision rules.

## Run

From the research-server checkout, run the following with the **finished** controlled novelty-only fit directory, containing fit.json and estimates.csv.

```bash
work=Code/final_draft/writeup/draft_1118/simulated_discount_pricing
sbatch "$work/run_simulated_discount_pricing.sh" "$CONTROLLED_NOVELTY_ONLY_FIT_DIR"
```

The job writes to simulated_discount_pricing_<job_id> inside the fit directory. The log is /scratch/dtm63837/Kilts_Panel/simulated_discount_<job_id>.log. The launcher reconstructs the saved fit's retained weekly input in server memory, using its saved sample restrictions and instrument definition, and verifies the saved household and week counts. It does not fit demand or estimate the first stage again because only baseline prices are needed.

If the estimation workflow already wrote a weekly input CSV, run directly in a research-server allocation:

```bash
python3 -B "$work/empirical_simulated_discount_pricing.py" \
  --weekly-input "$WEEKLY_INPUTS" --estimates "$CONTROLLED_ESTIMATES" \
  --output "$NEW_SERVER_OUTPUT"
```

For a development run with fewer environments and type nodes:

```bash
sbatch "$work/run_simulated_discount_pricing.sh" "$CONTROLLED_NOVELTY_ONLY_FIT_DIR" \
  --price-environments 8 --points-per-quintile 5
```

The production defaults are 100 price-pair representatives and 25 gamma points per quintile. Use --price-environments 0 to solve every distinct pair, --max-discount to change the cap, --grid-points to set the grid density, and --tolerance for scalar refinement in dollars. There is no random sampling or seed. Every invocation requires a new output directory. Keep raw input and the environment-level CSV files with observed baseline price pairs on the research server. The pooled tables and figures can be recovered locally.

## Observed price environments

The input is the estimation-panel plain-yogurt menu price (price_plain) in the original estimation units, dollars per package. The estimator builds direct menus by averaging distinct store/week/UPC quotes within flavor. The household-week table repeats those menus for households exposed to the same store and week. The pricing input gives each observed store-week menu one observation, regardless of the number of households exposed. Missing or nonpositive prices and rows with missing menu keys are excluded. If the zero_week_market_price flag is available, flagged exposures are excluded conservatively because it indicates fallback for at least one flavor and does not identify which flavor was filled. A direct observation of that store-week from an unflagged row can still be used. For older CSVs without the flag, use only an export whose prices are known to be direct store menus. The code rejects conflicting direct prices within a store-week.

Baseline pairs match prices seven calendar days apart at the same store. The store-week is the sampling unit because prices are formed at that level, within a market. The sample therefore gives equal weight to **eligible store-week pairs**, so markets represented by more covered stores can receive more total weight. There is no reweighting by households, quantities or nominal market population. Adjacent pairs may overlap across calendar weeks. This is a descriptive empirical distribution of environments, with no claim that pairs are statistically independent draws for inference.

Identical pairs are solved once and weighted by their frequency. For large samples, the script sorts exact price pairs by period-one and then period-two price, splits empirical pair ranks into equal-sized intervals, and selects the middle observed pair in each. Each representative carries its interval's weight. A single representative can stand for multiple intervals. The diagnostics report the exact and used price distributions so the approximation can be checked. With no consecutive matches, the default is to stop. The explicit --allow-same-price-fallback option uses the same observed menu price in both periods and labels the run accordingly.

## Demand, policies, and welfare

The controlled estimates supply the inside constant, plain increment, mean price coefficient, and fitted normal switching distribution. The price coefficient is the exact transformed population mean of the fitted lognormal magnitude. The original midpoint rule trims below the 5th and above the 95th fitted percentiles, divides the remaining range into five equal-mass quintiles, and integrates over heterogeneous types within each quintile. Types are persistent, and each price environment and initial state uses the same population. Initial histories are hypothetical and evaluated separately. The pooled table weights them equally.

Consumers choose plain or the composite outside option. The latter includes berry, other yogurt, and no yogurt, with deterministic utility normalized to zero. The plain utility uses the fitted plain intercept, the mean price coefficient, and gamma multiplied by the binary history term. The binary term equals −1 after plain and +1 after outside. The estimated flavor novelty index ranges from zero to one and is a different quantity. The first-stage price residual is absent from the theoretical binary utility. The price control enters through the fitted parameters. The exercise does not identify the causal effect of a retail discount.

Both firms observe the baseline price pair and the current purchase history. Quintile-targeted discount pricing additionally observes quintile, with no exact type information. For each baseline pair, common-discount pricing chooses one discount at each history and period for the whole type distribution. The resulting dollar price may differ across observed environments. Both regimes keep fixed beliefs when selecting each terminal price. The period-one objective then integrates each type's continuation profits against that type's own purchase probabilities. No household types are inferred and no purchase sequences are drawn from the panel.

The solver first optimizes the two terminal prices and then the two history-specific first-period prices. It optimizes over the price interval implied by the discount bounds and converts back to discount percentages. It tests both bounds, searches a dense grid, and refines local grid peaks and boundary intervals with bounded optimization. Each reported solution is checked against the grid and the no-discount alternative under its own continuation policy. The optimization file reports the refined objective gain and distance from the best grid point.

Consumer surplus is the logsum in dollars relative to availability of the outside option alone. First-period probabilities weight the two possible second-period histories. Profit equals revenue at zero marginal cost, and total welfare adds consumer surplus and profit within the binary model. Each regime uses the same type nodes and environments. Dollar differences compare targeted minus common. Percentage changes divide the dollar difference by the absolute common outcome. A zero common outcome makes the percentage undefined.

Within each terminal history, quintile-specific optimization must weakly beat the common policy evaluated on the same types and objective. The script checks that comparison. At the first-period reporting stage, the regimes have different terminal policies and the realized composition of types is selected by their first-period choices. The terminal optimization nevertheless uses fixed beliefs. Consequently the usual argument that targeting can copy the entire common policy does not establish an ex ante profit guarantee for this backward-induction rule. The synthetic benchmark checks that pooled profit weakly rises for the tested calibration, and the empirical diagnostics report any realized failures by history and for the pooled result.

## Outputs and validation

- baseline_price_summary.csv describes unique store-week menus and the exact and used period-specific pair marginals.
- price_environment_diagnostics.csv reports pair frequencies, representative weights, exclusions, and profit differences by initial history.
- optimal_discounts_by_quintile.csv and optimal_offered_prices.csv contain each pricing decision by environment and regime.
- welfare_by_quintile.csv, welfare_by_initial_state.csv, and aggregate_welfare.csv include common and targeted levels, dollar differences, and percentage changes.
- optimization_diagnostics.csv reports the finite-grid comparison and binding discount bounds.
- Five PDFs show the baseline distributions, the four discount decisions, the four offered-price decisions, six percentage welfare panels, and a separate six-panel dollar comparison. run_notes.json records the calibration and configuration.

Run validation without accessing research data:

```bash
python3 -B -m unittest discover -s simulated_discount_pricing -v
```

Run that command from the manuscript folder with NumPy, pandas, SciPy and Matplotlib installed. The tests compare the original and constrained solvers when bounds are slack, test the discount bounds, verify extreme-index probabilities and logsum, check homogeneous types and benchmark aggregate profit, check baseline dependence and repeated runs, and smoke-test all exhibits using temporary, explicitly synthetic inputs. Neither the original calibration nor the manuscript is modified by these commands.
