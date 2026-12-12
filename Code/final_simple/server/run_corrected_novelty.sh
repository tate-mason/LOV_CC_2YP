#!/bin/bash
#SBATCH --job-name=corrected_novelty
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=300G
#SBATCH --time=3-00:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/corrected_novelty_%j.log

set -euo pipefail
umask 077
if [[ "$(uname -s)" != Linux || -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this job with sbatch on Sapelo." >&2
    exit 1
fi
if [[ $# == 0 ]]; then
    root=/scratch/dtm63837/Kilts_Panel
    baseline="$root/rebuilds/run_49942107"
    fit="$baseline/fits/novelty_only_controlled_quarter_week_of_quarter_fe_50628092"
    reference="$baseline/data/summary_outputs/recovered_flavor_reference.csv"
    if [[ ! -f "$reference" ]]; then
        reference="$root/nielsen_extracts/nielsen_extracts/RMS/Reference_Documentation/2006-2020_Documentation/Latest_Flavor_2010.csv"
    fi
    set -- "$fit" "$reference" "$root/novelty_last_purchase_${SLURM_JOB_ID}"
elif [[ $# != 3 ]]; then
    echo "Usage: sbatch $0 [ORIGINAL_FIT_DIR DESCRIPTOR_CSV NEW_OUTPUT_DIR]" >&2
    exit 1
fi
script_dir="$(git rev-parse --show-toplevel)/Code/final_simple/server"
revision="$(git rev-parse HEAD)"
ml Python/3.12.3-GCCcore-13.3.0
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/corrected_novelty_mpl_${SLURM_JOB_ID}"
export PYTHONDONTWRITEBYTECODE=1
# Library diagnostics can include restricted values. The runner emits its own
# aggregate progress and writes a sanitized failure phase on error.
python3 "$script_dir/run_corrected_novelty.py" "$@" --code-revision "$revision" 2>/dev/null
