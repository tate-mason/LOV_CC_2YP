#!/bin/bash
#SBATCH --job-name=appendix_welfare_50743601
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/appendix_welfare_50743601_%j.log

set -eo pipefail
umask 077

if [[ "$(uname -s)" != Linux || -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this launcher with sbatch from the repository on Sapelo." >&2
    exit 1
fi

project="$(git -C "${SLURM_SUBMIT_DIR:?}" rev-parse --show-toplevel)"
builder="$project/Code/final_simple/supply/appendix_welfare_50743601_v1/build_appendix.py"

ml Python/3.12.3-GCCcore-13.3.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python3 -B -u "$builder" "$@"
