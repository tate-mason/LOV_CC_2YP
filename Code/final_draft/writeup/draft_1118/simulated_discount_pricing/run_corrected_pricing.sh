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
if [[ $# == 0 ]]; then
    reference="$baseline/data/summary_outputs/recovered_flavor_reference.csv"
    if [[ ! -f "$reference" ]]; then
        reference="$root/nielsen_extracts/nielsen_extracts/RMS/Reference_Documentation/2006-2020_Documentation/Latest_Flavor_2010.csv"
    fi
    set -- "$root/novelty_corrected_mapping_controlled" "$reference" \
        "$baseline/fits/novelty_only_controlled_quarter_week_of_quarter_fe_50628092" \
        "$root/novelty_corrected_pricing_${SLURM_JOB_ID}"
elif [[ $# != 4 ]]; then
    echo "Usage: sbatch $0 [CORRECTED_FIT_DIR DESCRIPTOR_CSV PRIOR_FIT_DIR NEW_OUTPUT_DIR]"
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
    "$@" --code-revision "$revision" 2>/dev/null
