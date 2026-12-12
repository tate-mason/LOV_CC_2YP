#!/bin/bash
#SBATCH --job-name=corrected_pricing
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/corrected_pricing_%j.log

set -eo pipefail
umask 077
if [[ "$(uname -s)" != Linux || -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit with sbatch on Sapelo."
    exit 1
fi
root=/scratch/dtm63837/Kilts_Panel
baseline="$root/rebuilds/run_49942107"
focal_flavor=plain
price_environments=100
while [[ "${1:-}" == "--focal-flavor" || "${1:-}" == "--price-environments" ]]; do
    case "$1" in
        --focal-flavor)
            focal_flavor="${2:-}"
            if [[ "$focal_flavor" != plain && "$focal_flavor" != berry ]]; then
                echo "Use --focal-flavor plain or --focal-flavor berry." >&2
                exit 1
            fi
            ;;
        --price-environments)
            price_environments="${2:-}"
            if [[ ! "$price_environments" =~ ^[1-9][0-9]*$ ]]; then
                echo "Use a positive integer for --price-environments." >&2
                exit 1
            fi
            ;;
    esac
    shift 2
done
refit=""
if [[ "${1:-}" == "--last-purchase" ]]; then
    if [[ $# != 2 || ! "$2" =~ ^[0-9]+$ || "$focal_flavor" != plain || "$price_environments" != 100 ]]; then
        echo "Usage: sbatch $0 --last-purchase DEMAND_JOB_ID" >&2
        exit 1
    fi
    refit="$2"
    shift 2
fi
if [[ $# == 0 ]]; then
    output_prefix=novelty_corrected_pricing
    if [[ "$focal_flavor" == berry ]]; then
        output_prefix=novelty_corrected_berry_pricing
    fi
    if [[ "$price_environments" != 100 ]]; then
        output_prefix="${output_prefix}_${price_environments}pairs"
    fi
    reference="$baseline/data/summary_outputs/recovered_flavor_reference.csv"
    if [[ ! -f "$reference" ]]; then
        reference="$root/nielsen_extracts/nielsen_extracts/RMS/Reference_Documentation/2006-2020_Documentation/Latest_Flavor_2010.csv"
    fi
    fit_dir="$root/novelty_corrected_mapping_controlled"
    if [[ -n "$refit" ]]; then
        fit_dir="$root/novelty_last_purchase_$refit"
        output_prefix=novelty_last_purchase_pricing
    fi
    set -- "$fit_dir" "$reference" \
        "$baseline/fits/novelty_only_controlled_quarter_week_of_quarter_fe_50628092" \
        "$root/${output_prefix}_${SLURM_JOB_ID}"
elif [[ $# != 4 ]]; then
    echo "Usage: sbatch $0 [--focal-flavor plain|berry] [--price-environments N] [CORRECTED_FIT_DIR DESCRIPTOR_CSV PRIOR_FIT_DIR NEW_OUTPUT_DIR]"
    exit 1
fi
project="$(git rev-parse --show-toplevel)"
revision="$(git rev-parse HEAD)"
ml Python/3.12.3-GCCcore-13.3.0
export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/corrected_pricing_mpl_${SLURM_JOB_ID}"
export PYTHONDONTWRITEBYTECODE=1
# Library error text can include restricted values. The runner logs safe failure phases.
python3 -u "$project/Code/final_draft/writeup/draft_1118/simulated_discount_pricing/recalibrate_corrected_pricing.py" \
    "$@" --code-revision "$revision" --focal-flavor "$focal_flavor" \
    --price-environments "$price_environments" 2>/dev/null

if [[ -n "$refit" ]]; then
    python3 -B -u "$project/Code/final_simple/supply/appendix_welfare_50743601_v1/build_appendix.py" \
        --job-dir "$4" --output-dir "$root/appendix_welfare_last_purchase_${SLURM_JOB_ID}"
fi
