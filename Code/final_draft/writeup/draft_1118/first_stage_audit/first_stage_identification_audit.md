# Identification audit for the same-flavor price control

**Finding from the code.** After week fixed effects, the instrument is exactly the residualized adjustment for subtracting the household's own DMA quote mean from a common weekly average. This holds with changing market coverage, missing own-market quotes and unequal household exposure counts. It is an identity for the instrument. The household store-menu price can differ from the quote mean. The saved regressions show considerable predictive association, but the instrument construction provides no independent common weekly supply-cost variation after week effects. I would replace this instrument for causal price identification.

**Execution status.** I traced the source and checked the saved first-stage output from fit 50623814. I independently verified the algebra with synthetic inputs and implemented server code that reproduces the first stage and measures the store-price wedge. The research server was unavailable in this environment. Empirical market counts, balanced-panel slopes, clustering comparisons, donor sensitivity and residualized plots remain pending. No confidential records were read for this audit. Demand, pricing and manuscript files were preserved.

## 1. What the code does

[estimation.py](../../../../final_simple/demand/estimation.py) filters the prepared purchase sample by year and valid positive price, assigns purchase dates to weeks ending Saturday, and constructs a deduplicated quote set. The quote key includes store, week, UPC, flavor, price and **consumer DMA**. A store/UPC/week quote can enter multiple consumer DMAs if their households visited the same store. The instrument averages quotes within each flavor–DMA–week and gives each other covered DMA equal weight. Repeated copies of the same quote within a DMA do not increase its weight. The stores and UPCs represented in the quote set can still affect the market mean.

The dependent variable is generally a **store–week–flavor menu price**. In a purchase week, the exposure store is the store with the most packages purchased, with ties broken by store code. The menu price averages distinct store/UPC/week quotes for that flavor. In observed shopping weeks without yogurt, missing store prices can be filled from the same consumer DMA and week. The fallback flag says at least one flavor was filled, so the audit excludes all flagged observations in a conservative sensitivity rather than assuming it identifies the affected flavor.

The regression gives each eligible household–week exposure with a covered price equal weight. The same DMA–week instrument can repeat across many households and stores. The estimator absorbs consumer DMA and week effects by alternating demeaning, then partials out the three flavor history variables. In this novelty-only fit those are measures of novelty relative to the preceding basket. The estimated slope is the regression of residualized price on residualized instrument. The squared residual correlation equals the partial \(R^2\).

## 2. The identity and its limits

For one flavor and week, let \(M_t\) be the number of DMAs with a usable quote mean \(Q_{mt}\), and \(\overline Q_t\) their equally weighted mean. For a household whose DMA is covered, the code implements

\[
Z_{mt}=\frac{M_t\overline Q_t-Q_{mt}}{M_t-1}
      =\overline Q_t+\frac{\overline Q_t-Q_{mt}}{M_t-1}.
\]

If the household's DMA has no quote, the code averages all covered DMAs, so \(Z_{mt}=\overline Q_t\). The *exclusion term* is the second term above in covered cells and zero elsewhere. The audit independently recreates the quote universe, reconstructs this decomposition and checks it against the instrument from the existing preparation pipeline to numerical tolerance on every retained exposure.

The national week mean is constant across households in that week. Week fixed effects remove it even when the regression gives some DMAs more weight through repeated exposures. Removing DMA effects and the novelty controls as well still removes that mean. **All residual instrument variation comes from the scaled own-DMA deviation and its coverage indicator.** Computing the other-DMA average directly after filtering out the local DMA, rather than subtracting its price from the total, preserves the same identity.

Within a week with covered own quotes, applying the same week demeaning to both sides gives \(\widetilde Z_{mt}=-\widetilde Q_{mt}/(M_t-1)\). If coverage is constant at \(M\) and the target DMAs are covered, the same scalar factor can also be taken through DMA effects and additional linear controls. Regressing the quote mean on its instrument then gives exactly \(-(M-1)\) if variation remains. If \(M_t\) changes, the coefficient after both fixed effects need not equal any single \(-(M_t-1)\). If own coverage is missing in some cells, the exclusion term is zero there.

In the first stage, the store price \(P_{imt}\) can differ from \(Q_{mt}\). On the own-covered sample, the audit writes \(P_{imt}=Q_{mt}+(P_{imt}-Q_{mt})\) and reports the separate contributions of the quote mean and the store-menu wedge to the slope under the same fixed effects and history controls. Differences in store and UPC composition, missing prices and repeated exposures can change both the slope and partial \(R^2\). When a flavor price is filled directly from its DMA mean, the wedge for that observation is zero. The exact size of the store-menu wedge in the current data requires the server run.

If local demand shocks enter the own-DMA quote mean, the residual instrument carries them with a negative sign. The strong negative first stage can therefore reflect the construction. The algebra identifies the source of variation in the instrument. It cannot measure covariance with an unobserved demand error or establish the exclusion restriction.

## 3. What the saved first stage shows

The residual correlations below are recovered from the sign of the saved coefficient and the square root of its partial \(R^2\). The original export does not contain DMA, DMA–week or distinct instrument counts. Those fields remain blank in the local CSV until the empirical audit. [Saved first stage](../../../../../fixed_inst/first_stage.csv) · [Local diagnostic extract](first_stage_diagnostics.csv)

| Flavor | Slope | Household SE | Clustered F | Residual correlation | Partial R² | Household–weeks | Households |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | −60.407 | 0.162 | 139,374.8 | −0.894 | 0.800 | 1,828,493 | 15,584 |
| Berry | −115.599 | 0.129 | 798,509.7 | −0.833 | 0.694 | 1,874,455 | 15,678 |
| Other | −160.273 | 0.432 | 137,579.3 | −0.471 | 0.222 | 2,008,788 | 15,750 |

A slope equals the residual correlation times the ratio of residualized price SD to residualized instrument SD. That ratio is about 68 for plain, 139 for berry and 340 for other. These are not estimates of \(M_t-1\), since the dependent variable is a store price and coverage varies. A small instrument scale can produce a very large slope, even without an equally large correlation. The reported F is the squared household-clustered t-statistic on the excluded instrument. It measures predictive significance under that variance estimator, not validity.

Household clustering allows dependence across observations for the same household. It does not generally allow dependence across households that share a DMA or week. The audit compares household, DMA–week, DMA, week, and two-way DMA/week clustering. The two-way comparison adds the DMA and week components and subtracts their intersection. The code uses the original cluster-count adjustment for comparability and leaves undefined or negative variances blank. These are sensitivity comparisons. Overlapping donors, common stores and dependence across markets and weeks may require a different inference design. Clustering cannot remove the mechanical relationship. [Cameron, Gelbach and Miller, *Robust Inference With Multiway Clustering*](https://faculty.econ.ucdavis.edu/faculty/cameron/research/JBESpaper2009version.pdf)

## 4. Server diagnostics

- **Exposure** uses the actual first-stage dependent variable and instrument. It reports correlations and slopes before controls, after week effects, after DMA and week effects, and after additionally partialling out novelty. The final row for each flavor must reproduce the saved coefficient, SE, F, partial \(R^2\) and observation count. It reports market counts and distinct instrument values both as stored and rounded to suppress floating-point noise.
- **DMA–week exposure mean** gives each exposure cell one regression observation. **DMA–week quote universe** does the same using the quote means used to construct the instrument. Balanced variants compare both price measures in weeks with the most frequently observed exact quote-DMA set. They compare slopes against the implied \(-(M-1)\). Limited balanced coverage can make some slopes undefined.
- **Exposure decomposition** checks the additive identity and reports the residual SD of the national mean and exclusion term and their contribution to the price–instrument covariance. **Quote-covered decomposition** separates the quote mean from the store-menu wedge. Compare with the sensitivity excluding all rows flagged for a market price fill, and the version that deduplicates those direct store exposures.
- **Coverage** reports missing own markets, varying donor counts, repeated instrument values within cells and fallback flags. **Shared quote coverage** reports how often a store/UPC/week quote belongs to more than one consumer DMA.
- **Matched original and disjoint donor** rows are optional. They compare both instruments on the exact same sample and with the same controls.

The plots use quantile-bin averages and omit bins with fewer than 30 rows or ten distinct DMA–week cells. The outputs contain no date, market name, individual price record, or household identifier.

## 5. Alternatives and recommendation

1. **Prespecified distant donor bundles.** Choose comparison markets in advance from geography or distribution links. Keep donors outside the target estimation sample and use at least two different donor bundles so week effects do not absorb all variation. The exclusion restriction requires donor shocks to carry common costs without being correlated with target-market unobserved demand. Distance can reduce correlated demand and shared-store overlap, but can also weaken correlated costs. Shared retailers and national promotions can violate exclusion at long distances. Verify physical store overlap since a consumer DMA is not a store location. The optional test implements fixed, equally weighted, same-flavor donor bundles and requires full bundle coverage in a week.
2. **Same UPC in distant markets.** This controls product composition more directly. A full UPC-week leave-one-out mean still has the same identity when built from a common universe containing the target. Use separate preselected donors. Keep basket weights fixed in advance. The exclusion restriction still rules out common UPC-specific demand shocks and correlated promotion decisions.
3. **External cost variation.** Predetermined exposure to delivered input or freight cost shocks can retain cross-market variation after week effects. The supply-side variable must influence demand through price, with plausible independence from demand shocks and effects through quality, availability or promotions addressed. A purely national weekly cost level is absorbed by week effects. No documented usable geographic donor map or matched external cost series was found in the project files searched, so there is no empirical alternative-instrument result here. [Nevo, *Measuring Market Power in the Ready-to-Eat Cereal Industry*](https://captgouda24.github.io/nicholas-decker.github.io/pdfs/Nevo_Measuring_Market_Power.pdf)

**Recommendation.** Retain week fixed effects and replace the current all-other-DMA average before using it for causal price identification. The smallest code change once a credible candidate is available is to replace construction of the flavor-specific IV columns in preparation. Record the donor or cost design and coverage in fit metadata. Keep the local-price outcome, first-stage controls, residual construction and demand likelihood. Compare instruments on a shared sample and review relevance, overlap and the economic exclusion restriction before refitting. If no defensible candidate is available, withhold the causal price-endogeneity interpretation.

## 6. Reproduce

From the research-server checkout, submit the audit for the saved fit:

    audit=Code/final_draft/writeup/draft_1118/first_stage_audit
    sbatch "$audit/run_first_stage_audit.sh" \
      /scratch/dtm63837/Kilts_Panel/rebuilds/run_49942107/fits/novelty_only_controlled_50623814

The output is a new first_stage_audit_<job_id> folder inside that fit, with a full first_stage_diagnostics.csv and two aggregate PDFs. The job reconstructs preparation and reproduces the first stage. It never calls the demand optimizer. The optional --donor-map argument takes a server CSV with target_dma and donor_dma columns.

From the manuscript directory, reproduce the synthetic demonstration in a new directory:

    python3 -B first_stage_audit/synthetic_audit.py --output /path/to/new/synthetic_output

The synthetic example has 14 DMAs, common weekly variation, heterogeneous store prices and unequal exposure counts. The quote regression gives a slope of −13 and correlation of −1 after week effects. The store-price slope differs. Four tests check the balanced identity, changing and missing coverage, the disjoint-donor diagnostic, and the plot disclosure rule. [Synthetic diagnostic CSV](synthetic_example/synthetic_diagnostics.csv) · [Synthetic DMA plot](synthetic_example/dma_quote_price_instrument.pdf) · [Synthetic exposure plot](synthetic_example/exposure_price_instrument.pdf)
