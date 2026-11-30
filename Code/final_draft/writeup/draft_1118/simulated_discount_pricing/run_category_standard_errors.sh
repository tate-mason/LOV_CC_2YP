#!/bin/bash
#SBATCH --job-name=yogurt_se
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=300G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/yogurt_se_%j.log

set -eo pipefail
umask 077
server_root=/scratch/dtm63837/Kilts_Panel
if [[ "$(uname -s)" != Linux || ! -d "$server_root" || -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'Submit with sbatch on Sapelo.' >&2
    exit 1
fi
if [[ $# -ne 1 ]]; then
    echo 'Usage: sbatch run_category_standard_errors.sh OVERNIGHT_RUN_DIRECTORY' >&2
    exit 1
fi
ml Python/3.12.3-GCCcore-13.3.0
set -u
project="$server_root/LOV_CC_2YP"
run="$1"
baseline="$server_root/rebuilds/run_49942107"
prior_fit="$baseline/fits/novelty_only_controlled_quarter_week_of_quarter_fe_50628092"
output="$run/inference_${SLURM_JOB_ID}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-8}"
python3 -B -u "$project/Code/final_draft/writeup/draft_1118/simulated_discount_pricing/category_standard_errors.py" \
    --category-results "$run/category/RESULTS_ONLY" --fit-dir "$prior_fit" \
    --sample "$run/summary/yogurt_estimation_sample.parquet" \
    --flavors "$run/summary/estimation_flavor_reference.csv" \
    --panel "$baseline/data/merged_panel.parquet" --output "$output"
tar -czf "$output/category_standard_errors.tgz" -C "$output" \
    covariance.csv standard_errors.csv demand-estimates.tex inference_audit.json
printf 'Results-only archive: %s\n' "$output/category_standard_errors.tgz"
