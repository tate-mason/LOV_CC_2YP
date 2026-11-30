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
if [[ "$(uname -s)" != Linux || -z "${SLURM_JOB_ID:-}" || $# != 3 ]]; then
    echo "Submit with sbatch: $0 ORIGINAL_FIT_DIR CORRECTED_SUPPLEMENTED_DESCRIPTOR_CSV NEW_OUTPUT_DIR" >&2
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
