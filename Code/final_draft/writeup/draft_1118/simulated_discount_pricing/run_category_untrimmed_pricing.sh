#!/bin/bash
#SBATCH --job-name=yogurt_no_trim
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=300G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/yogurt_no_trim_%j.log

set -eo pipefail
umask 077
server_root=/scratch/dtm63837/Kilts_Panel
if [[ "$(uname -s)" != Linux || ! -d "$server_root" || -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'Submit with sbatch on Sapelo.' >&2
    exit 1
fi
if [[ $# -ne 1 ]]; then
    echo 'Usage: sbatch run_category_untrimmed_pricing.sh OVERNIGHT_RUN_DIRECTORY' >&2
    exit 1
fi
ml Python/3.12.3-GCCcore-13.3.0
set -u

project="$server_root/LOV_CC_2YP"
run="$1"
baseline="$server_root/rebuilds/run_49942107"
prior_fit="$baseline/fits/novelty_only_controlled_quarter_week_of_quarter_fe_50628092"
output="$run/plain_untrimmed_${SLURM_JOB_ID}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${output}_matplotlib"
python3 -B -u "$project/Code/final_draft/writeup/draft_1118/simulated_discount_pricing/category_plain_only.py" \
    --category-results "$run/category/RESULTS_ONLY" --fit-dir "$prior_fit" \
    --sample "$run/summary/yogurt_estimation_sample.parquet" \
    --flavors "$run/summary/estimation_flavor_reference.csv" \
    --panel "$baseline/data/merged_panel.parquet" --output "$output" --no-trim
tar -czf "$output/category_untrimmed_pricing.tgz" -C "$output" \
    pricing_audit.json changes_by_initial_history.csv changes_by_quintile.csv plain_offered_prices.csv \
    discount-summary.tex baseline-summary.tex untrimmed-distribution.pdf \
    welfare_percentage_changes.pdf optimal_offered_prices.pdf observed_baseline_price_distribution.pdf \
    optimal_discounts.pdf welfare_by_initial_history.pdf
printf 'Results-only archive: %s\n' "$output/category_untrimmed_pricing.tgz"
