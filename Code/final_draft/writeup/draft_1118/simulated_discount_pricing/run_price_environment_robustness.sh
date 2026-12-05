#!/bin/bash
#SBATCH --job-name=price_pair_comparison
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/price_pair_comparison_%j.log

set -eo pipefail
umask 077
root=/scratch/dtm63837/Kilts_Panel
project="$(git rev-parse --show-toplevel)"
work="$project/Code/final_draft/writeup/draft_1118/simulated_discount_pricing"

if [[ "${1:-}" == --compare ]]; then
    if [[ $# != 4 || -z "${SLURM_JOB_ID:-}" ]]; then
        echo "The comparison runs as a dependent Slurm job." >&2
        exit 1
    fi
    ml Python/3.12.3-GCCcore-13.3.0
    output="$root/price_pair_robustness_${SLURM_JOB_ID}.csv"
    temporary="$(mktemp "${output}.XXXXXX")"
    trap 'rm -f -- "$temporary"' EXIT
    python3 -B "$work/compare_price_environments.py" "$2" "$3" "$4" > "$temporary"
    ln -- "$temporary" "$output"
    printf 'Discount and welfare comparison: %s\n' "$output"
    exit 0
fi

if [[ $# -gt 1 ]]; then
    echo "Usage: bash $0 [COMPLETED_100_PAIR_RUN_DIRECTORY]" >&2
    exit 1
fi
baseline="$(realpath "${1:-$root/novelty_corrected_pricing_50741877}")"
if [[ ! -f "$baseline/execution_status.json" || ! -f "$baseline/manifest.json" ]]; then
    echo "The 100-pair baseline run is missing its execution status or manifest." >&2
    exit 1
fi

job_200="$(sbatch --parsable --chdir="$project" "$work/run_corrected_pricing.sh" --price-environments 200)"
job_200="${job_200%%;*}"
printf '200-pair job: %s\n' "$job_200"
job_500="$(sbatch --parsable --chdir="$project" "$work/run_corrected_pricing.sh" --price-environments 500)"
job_500="${job_500%%;*}"
printf '500-pair job: %s\n' "$job_500"

comparison="$(sbatch --parsable --chdir="$project" --dependency="afterok:$job_200:$job_500" \
    --kill-on-invalid-dep=yes "$work/run_price_environment_robustness.sh" --compare "$baseline" \
    "$root/novelty_corrected_pricing_200pairs_$job_200" \
    "$root/novelty_corrected_pricing_500pairs_$job_500")"
comparison="${comparison%%;*}"
printf 'Comparison job: %s\nComparison CSV: %s/price_pair_robustness_%s.csv\n' \
    "$comparison" "$root" "$comparison"
