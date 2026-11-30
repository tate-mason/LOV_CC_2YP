#!/bin/bash
#SBATCH --job-name=yogurt_overnight
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=500G
#SBATCH --time=36:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/yogurt_overnight_%j.log
#SBATCH --mail-user=dtm63837@uga.edu
#SBATCH --mail-type=END,FAIL

set -eo pipefail
umask 077
server_root=/scratch/dtm63837/Kilts_Panel
if [[ "$(uname -s)" != Linux || ! -d "$server_root" || -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'Submit with sbatch on the research server.' >&2
    exit 1
fi

ml Python/3.12.3-GCCcore-13.3.0
set -u

project="$server_root/LOV_CC_2YP"
baseline="$server_root/rebuilds/run_49942107"
data="$baseline/data"
prior_fit="$baseline/fits/novelty_only_controlled_quarter_week_of_quarter_fe_50628092"
reference="$data/summary_outputs/recovered_flavor_reference.csv"
if [[ ! -f "$reference" ]]; then
    reference="$server_root/nielsen_extracts/nielsen_extracts/RMS/Reference_Documentation/2006-2020_Documentation/Latest_Flavor_2010.csv"
fi
for input in "$data/merged_panel.parquet" "$data/yogurt_estimation_sample.parquet" "$prior_fit/fit.json" "$prior_fit/point_estimates.csv" "$reference"; do
    [[ -r "$input" ]] || { printf 'Missing server input: %s\n' "$input" >&2; exit 1; }
done

run=$(mktemp -d "$server_root/rebuilds/yogurt_overnight_${SLURM_JOB_ID}.XXXXXX")
summary="$run/summary"
category="$run/category"
mkdir "$run/matplotlib_cache"
export MPLCONFIGDIR="$run/matplotlib_cache"
export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-8}"
printf 'Server output directory: %s\n' "$run"

# Bundle an explicit allowlist, including completed stages if a later stage fails.
stage=dependencies
bundle_results() {
    local status=$?
    trap - EXIT
    local path mode
    local -a approved files
    printf 'stage=%s\nexit_status=%s\n' "$stage" "$status" > "$run/run_status.txt"
    approved=(run_status.txt
        summary/full_panel_vs_yogurt.tex summary/summary_sample_flow.csv
        summary/observed_shopping_week_transitions.csv summary/observed_shopping_week_audit.csv
        summary/flavor_mapping_audit.csv summary/flavor_shares.pdf summary/flavor_hhi_histogram.pdf
        summary/yogurt_dynamics.tex summary/aggregated_flavors/yogurt_dynamics.tex
        summary/aggregated_flavors/yogurt_flavor_shares.tex summary/aggregated_flavors/flavor_transitions.pdf
        summary/full_panel_head_age.tex summary/full_panel_income.tex
        summary/full_panel_race_original.tex summary/full_panel_hispanic_origin.tex
        summary/repeat_yogurt_shopping_head_age.tex summary/repeat_yogurt_shopping_income.tex
        summary/repeat_yogurt_shopping_race_original.tex summary/repeat_yogurt_shopping_hispanic_origin.tex
        category/RESULTS_ONLY/sample_audit.json category/RESULTS_ONLY/optimization_status.json
        category/RESULTS_ONLY/point_estimates.csv category/RESULTS_ONLY/fit_summary.json
        category/RESULTS_ONLY/fit_check_by_history.csv category/RESULTS_ONLY/parameter_comparison.csv
        category/RESULTS_ONLY/gamma_distribution.csv category/RESULTS_ONLY/price_structure_comparison.csv
        category/RESULTS_ONLY/pricing_settings.json category/RESULTS_ONLY/README.md)
    for mode in common_price separate_flavor_prices; do
        for path in solver_diagnostics.csv price_policies.csv quintile_outcomes.csv             welfare_revenue_percentage_changes.csv pricing_results.pdf             observed_initialization_outcomes.csv observed_initialization_percentage_changes.csv             revenue_contributions.csv prices.png prices_other.png prices_berry.png prices_plain.png             welfare_revenue_changes.png; do
            approved+=("category/RESULTS_ONLY/$mode/$path")
        done
    done
    files=()
    for path in "${approved[@]}"; do
        if [[ -f "$run/$path" && ! -L "$run/$path" ]]; then
            files+=("$path")
        fi
    done
    tar -czf "$run/yogurt_results.tgz" -C "$run" "${files[@]}"
    printf 'Aggregate archive to copy back: %s\n' "$run/yogurt_results.tgz"
    exit "$status"
}
trap bundle_results EXIT

requirements="$project/Code/final_simple/requirements.txt"
python3 -m pip install -q -r "$requirements"

stage=summary_and_data
python3 -B -u "$project/Code/final_draft/data_code/summ_stats.py"     --data-dir "$data" --flavors "$reference" --output "$summary"     --first-year 2006 --last-year 2015 --household-batches 16

stage=estimation_and_pricing
python3 -B -u "$project/Code/final_simple/server/run_category_switching.py"     --fit-dir "$prior_fit" --output "$category"     --sample "$summary/yogurt_estimation_sample.parquet"     --flavors "$summary/estimation_flavor_reference.csv"     --panel "$data/merged_panel.parquet"     --workers "${SLURM_CPUS_PER_TASK:-8}" --draws 128 --starts 3
stage=complete
