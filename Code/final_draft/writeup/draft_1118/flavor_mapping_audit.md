# Audit of corrected yogurt flavor mapping

**Verdict.** The saved summary exports establish a large, quantity-preserving flavor reclassification. They also establish the change in the displayed plain repeat share. The reported coefficient changes combine that reclassification with a different likelihood, history regressor, price-coverage rule, and treatment of price endogeneity. The saved outputs cannot identify a mapping-only effect on the coefficients.

## 1. Mapping and sample

The old summary classifier checked for plain or unflavored text before berry patterns. The corrected classifier checks for berry first, recognizes descriptor-only short codes such as `st`, `bb`, and `rby`, recognizes `pln` as plain, and revises several text patterns. This was a broader change than reversing precedence. Each rule chain produces one of plain, berry, or other. The summary builder takes the first reference row per normalized UPC and rejects unmatched purchases before constructing weekly baskets. This verifies how the code enforces one resolved group per purchased UPC. The aggregate exports cannot independently reproduce the one-to-one join or check that every duplicate UPC was resolved appropriately. In both exports each of the 1,180 observed detailed labels happens to appear in exactly one resolved group after collapsing conflict flags. [Summary construction](../../data_code/summ_stats.py) · [Corrected classification rules](../../../final_simple/flavor_specs.py)

| Old group | Corrected group | Detailed labels | Packages moved | Purchase lines moved |
|---|---|---:|---:|---:|
| Other | Berry | 367 | 467,004 | 230,321 |
| Plain | Berry | 12 | 10,727 | 5,039 |
| Other | Plain | 1 | 770 | 541 |
| Berry | Other | 3 | 43 | 18 |

All 383 changed labels are in the [reclassification CSV](flavor_reclassification_counts.csv). Package and purchase-line totals agree within **every** detailed label. The two exports each contain 1,416,519 packages across 682,040 matched purchase lines. Plain lost 10,727 packages to berry and gained 770 from the `pln` label; net plain fell by 9,957 packages, or 10.0%. Exact `plain` stayed at 78,165 packages. The overall shares shifted from 7.03%, 14.60%, and 78.37% to 6.33%, 48.33%, and 45.35% for plain, berry, and other, respectively, up to rounding. [Old mapping audit](summary_audit_results.E8Zv39/flavor_mapping_audit.csv) · [Corrected results archive](../../../../yogurt_results.tgz)

The two summary versions have byte-identical sample-flow, observed-shopping-week audit, and binary transition exports. Both retain 15,106 repeat matched buyers and 282,648 matched yogurt purchase weeks for the descriptive analysis. The full observed-shopping-week audit reports 2,951,610 weeks and zero weeks with invalid yogurt quantity in both summaries. This confirms unchanged exported counts, quantities, and category-level transitions. Exact household and week membership could not be checked from aggregate exports. The estimation samples are separate from this descriptive sample and differ below.

The corrected summary labels purchase lines by UPC and uses that mapping for both its flavor shares and its prepared estimation sample. The category refit consumes the stored labels for flavor counts and price quotes. It identifies any-yogurt choices and previous yogurt status from the full panel; its history regressor therefore does not use the assigned flavor. Flavor labels still affect menus and which weeks pass price coverage. The corrected fit and plain-only pricing audit record the same mapping fingerprint, and the fit records the prior point-estimate fingerprint. The prior fit metadata gives its own prepared sample and mapping paths, but has no mapping fingerprint tying that fit to the old heatmap audit. [Summary construction](../../data_code/summ_stats.py) · [Category refit input construction](../../../final_simple/server/run_category_switching.py) · [Prior fit metadata](../../../../novelty_only_controlled_quarter_week_of_quarter_fe_50628092/fit.json)

## 2. Figure 8 transitions

Figure 8 restricts to two yogurt purchase weeks seven days apart in the same household, each with exactly one **grouped** flavor. The code divides each cell count by the total for its previous-flavor row. The heatmap is therefore a descriptive statistic on adjacent calendar weeks. The category model uses consecutive observed shopping weeks, including weeks with no yogurt and pairs across calendar gaps. [Transition construction](../../data_code/summ_stats.py)

| Previous flavor | Current plain, old → corrected | Current berry, old → corrected | Current other, old → corrected |
|---|---:|---:|---:|
| Plain | 80% → 83% | 2% → 7% | 18% → 10% |
| Berry | 2% → 2% | 53% → 80% | 45% → 18% |
| Other | 2% → 2% | 6% → 21% | 92% → 76% |

These are the displayed values. Individual cells were rounded, so rows may total 99% instead of 100%. The corrected summary reports 40,382 eligible pairs across all rows and a 21.13% overall switching rate, implying a 78.87% repeat rate. The saved old export provides neither total eligible pairs nor overall switching and repeat rates. Neither archive has exact cell counts, plain starting totals, or the number of pairs entering or exiting eligibility. Those fields are blank in the [transition comparison](flavor_transition_comparison.csv). [Old heatmap](summary_audit_results.E8Zv39/aggregated_flavors/flavor_transitions.pdf) · [Corrected heatmap](assets/plain_only_20261130/aggregated_flavors/flavor_transitions.pdf)

Let N count plain-to-plain pairs and D count all eligible pairs starting in plain. Using the rounded percentages,

$$
\frac{N_{\mathrm{new}}/N_{\mathrm{old}}}{D_{\mathrm{new}}/D_{\mathrm{old}}}
= \frac{N_{\mathrm{new}}/D_{\mathrm{new}}}{N_{\mathrm{old}}/D_{\mathrm{old}}}
\approx \frac{0.83}{0.80} = 1.0375 .
$$

The numerator grew faster, or shrank less, than the denominator in proportional terms. The change in share cannot establish the sign of the count change.

The mapping audit identifies 12 labels that moved from plain to berry, including `plain/st` (3,454 packages), `plain/bb` (2,154), and `plain/cherry pomegranate` (1,692). `pln` moved from other to plain (770). Quantities by label cannot establish the contribution of each blend to the plain row. For example, a pair of plain and `plain/st` weeks can go from plain → plain to plain → berry. A week containing both can become mixed and leave the eligible sample. A week mixing old other and berry may become a single berry week and enter the sample. These mechanisms can change repeat and switch classifications in either direction.

## 3. Novelty

The prior regressor for each flavor was the previous week's share of other yogurt flavors, with zero when there was no adjacent calendar-week basket supplying history. The corrected category model applies the same signed history to all three inside flavors, −1 after yogurt and +1 after no yogurt in the previous actual observed shopping week. A switch between yogurt flavors does not change that category history. The two regressors have different units and ranges. [Legacy history construction](../../../final_simple/demand/estimation.py) · [Category likelihood](../../../final_simple/demand/category_switching.py)

The corrected sign has mean 0.5540 and population SD 0.8325 on the 2,326,375 scoring weeks. Its 5th percentile is −1 and its 25th, 50th, 75th, and 95th percentiles are +1. Those values apply to all three flavor alternatives because each scoring week has a complete menu. The [novelty comparison](novelty_comparison.csv) records this as context. It leaves matched novelty distributions, fraction changed, and mean absolute change blank. Those require rebuilding the **same** previous-share measure with both mappings and joining at household-week-alternative level on Sapelo. Figure 8 establishes that displayed repeat rates changed by origin flavor; it cannot distinguish changes on common pairs from the effect of changed eligibility. Binary yogurt/no-yogurt transitions in the descriptive exports were identical.

## 4. Estimation inputs

| Input | Previous saved fit | Corrected saved fit |
|---|---|---|
| Population and scoring sample | Single-person matched-yogurt cohort with full-panel calendar. 15,752 households and 2,034,618 scored weeks. | Single-person matched-yogurt cohort with full-panel calendar. 15,808 candidate households, 3,014,425 observed weeks, 15,581 fitted households, and 2,326,375 scored weeks. Exact overlap is unavailable. |
| Outcome and outside choice | Flavor package counts and a constructed outside count of `max(7 − yogurt packages, 0)`. Count-weighted log choice probabilities. | One indicator for any yogurt from the full panel. Outside means no yogurt that week. Observations with known yogurt status but incomplete flavor baskets can contribute. |
| Availability and exclusions | Covered purchased alternatives, all flavor prices for zero-purchase weeks, and complete instruments. At least two usable weeks. | All three flavor prices plus known current and previous yogurt status. At least two usable weeks and known initial status. History is built before price exclusions. The audit reports 677,252 weeks excluded for price coverage. |
| Price units and menus | Quoted price in dollars from the merged records. Mean deduplicated UPC quote within store-week-flavor. Same-week consumer-DMA fallback for missing prices on zero-purchase weeks. | Same quoted dollar input and store-week-flavor aggregation principle. Same-week DMA fallback for missing flavor cells throughout the observed calendar. Store or market assignment can also differ through the calendar construction. A matched price comparison was not exported. |
| Instrument and control | Equal-weight mean of same-flavor prices across other DMAs in the same week. Separate flavor first stages with the history controls, DMA, year-quarter, and recurring week-of-quarter fixed effects. Dollar residual enters demand. | No instrument or first-stage residual enters the likelihood. No corrected first-stage estimates are saved for this specification. |
| Likelihood history | Adjacent-calendar prior basket shares by flavor, no habit stock. | Previous observed yogurt status shared across flavors, no habit stock. |
| Integration and optimization | Final 128 antithetic normal draws, seed 306, three starts, and up to 600 iterations. Current legacy optimizer uses L-BFGS-B with analytic gradient and 0.5-SD start perturbations. | Same final draw count, seed, start count, iteration cap, optimizer family, and documented tolerances. Added a 32-draw preliminary fit, uses prior estimates for initialization, and perturbs refined starts at scale 0.2. |
| Parameter transformations | Common flavor constants with other as reference, negative lognormal alpha, normal switching coefficient. | Same reference category and distribution families. Mean alpha still equals $-\exp(\mu_\alpha+\sigma_\alpha^2/2)$. The coefficient on history has a different interpretation. |

The old first-stage residual SDs were $0.5135 for other, $0.5203 for berry, and $0.8662 for plain. Relabeling UPCs changes which quotes enter the flavor-specific store and DMA averages. Under the legacy specification that can affect prices, leave-own-DMA instruments, availability, first-stage controls, and residuals even on common household-weeks. The corrected category likelihood omits the residual entirely. A mapping-only residual comparison would require re-running the **legacy first stage only** twice using the same raw input, universe of retail quotes, instrument and fixed effects. No structural demand optimization is needed to measure those input differences. [Prior first stage](../../../../novelty_only_controlled_quarter_week_of_quarter_fe_50628092/first_stage.csv) · [Prior estimator](../../../final_simple/demand/estimation.py) · [Corrected estimator](../../../final_simple/server/run_category_switching.py)

## 5. Coefficients and fit

- **Flavor constants.** Berry's large expansion and the contraction of the reference group can change relative flavor constants. The berry-versus-outside index at zero price and history, $\beta_0+\beta_{\mathrm{berry}}$, moved from roughly −1.339 to −0.680. The corresponding plain index moved from −0.759 to −0.777, even though the plain increment relative to other flipped sign. These indexes are arithmetic comparisons at the zero reference point. The outside choice and likelihood differ across fits.
- **Price sensitivity.** The fitted mean changed from (-3.3775) to (-1.2434). The mapping changes the composition of price quotes, and the new fit changes the fallback, outcome, and control-function treatment. None of the saved diagnostics isolates the direction or size attributable to the mapping alone.
- **Switching heterogeneity.** The smaller fitted gamma SD is compatible with a different switching margin, because the old model responds to the composition of a yogurt basket and the new one responds to any yogurt versus no yogurt. The two SDs cannot establish that within-flavor tastes became less heterogeneous after relabeling.
- **Fit.** The saved negative likelihoods, 3,728,319.51 and 1,040,873.35, use different outcomes, contributions, and observations. Their levels do not measure improvement. The corrected category check reports 41.16% observed versus 36.03% predicted participation following yogurt, and 16.98% observed versus 23.91% predicted following no yogurt. The model understates the observed history gap by about 12.1 percentage points. The saved corrected fit check exports category participation only, so it does not support an observed-versus-predicted flavor-share comparison.

## What remains unresolved

1. **Confirmed construction changes.** The resolved categories, reported flavor shares, and displayed transition rows changed while the descriptive quantities, sample counts, and category transitions were preserved. The two saved estimations also differ in outcome, history, scoring sample, coverage, and first-stage treatment.
2. **Expected mechanical consequences.** Changing the grouped flavor can turn a repeat into a switch, or make a pair eligible or ineligible. It changes flavor-level baskets and menu cells and can change legacy novelty, instruments, and residuals.
3. **Requires investigation.** Recover the original resolved UPC table used for the old summary and separately verify the one used by the old controlled fit. With both old and corrected mappings available on Sapelo, hold the purchase inputs fixed, reproduce the two published heatmaps and their coverage totals, then match pair keys in server memory to count entries, exits, and changes in the plain row. In a separate pass, rebuild both versions of the legacy household-week inputs and first stages with common settings, compare the overlapping keys and summarize novelty, quantities, prices, IVs, and residuals by flavor. Export only aggregate diagnostics. A structural refit would only be needed later to estimate how the coefficients move under a mapping-only counterfactual; the existing two fits cannot answer that question.

Blank CSV fields mark statistics that could not be recovered from the aggregate exports. No model, pipeline, or saved fit was changed for this audit.
