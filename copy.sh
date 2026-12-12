#!/bin/bash

set -euo pipefail

JOBID="${1:?Usage: bash collect_pricing.sh 51001417}"

ROOT=/scratch/dtm63837/Kilts_Panel
PRICING="$ROOT/novelty_last_purchase_pricing_${JOBID}"
APPENDIX="$ROOT/appendix_welfare_last_purchase_${JOBID}"
OUTPUT="$ROOT/pricing_results_${JOBID}"

mkdir -p "$OUTPUT/appendix"

# Aggregate Pricing and Welfare Results
cp "$PRICING"/aggregate_welfare.csv "$OUTPUT/"
cp "$PRICING"/welfare_by_initial_state.csv "$OUTPUT/"
cp "$PRICING"/welfare_by_quintile.csv "$OUTPUT/"
cp "$PRICING"/optimal_offered_prices.csv "$OUTPUT/"
cp "$PRICING"/optimal_discounts_by_quintile.csv "$OUTPUT/"
cp "$PRICING"/switching_quintiles.csv "$OUTPUT/"
cp "$PRICING"/baseline_price_summary.csv "$OUTPUT/"

# Main body tables
cp "$PRICING"/baseline-summary.tex "$OUTPUT/"
cp "$PRICING"/discount-summary.tex "$OUTPUT/"

cp "$PRICING"/raw-distribution.pdf "$OUTPUT/"
cp "$PRICING"/trimmed-distribution.pdf "$OUTPUT/"
cp "$PRICING"/observed_baseline_price_distribution.pdf "$OUTPUT/"
cp "$PRICING"/optimal_discounts.pdf "$OUTPUT/"
cp "$PRICING"/optimal_offered_prices.pdf "$OUTPUT/"
cp "$PRICING"/discount_difference_from_uniform.pdf "$OUTPUT/"
cp "$PRICING"/welfare_percentage_changes.pdf "$OUTPUT/"
cp "$PRICING"/welfare_by_initial_history.pdf "$OUTPUT/"

# Appendix tables and aggregate results
for FILE in \
    appendix_cs_by_period \
    appendix_profit_by_period \
    appendix_welfare_dollar_levels \
    outside_q1_cs_decomposition
do
    cp "$APPENDIX/${FILE}.tex" "$OUTPUT/appendix/"
    cp "$APPENDIX/${FILE}.csv" "$OUTPUT/appendix/"
done
cp "$APPENDIX"/quintile_aggregate_contributions.csv "$OUTPUT/appendix/"

