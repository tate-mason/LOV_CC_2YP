#!/bin/bash
#SBATCH --job-name=observed_history
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/observed_history_%j.log
set -eo pipefail
umask 077
ml Python/3.12.3-GCCcore-13.3.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/observed_history_mpl_${SLURM_JOB_ID}"
project="$(git rev-parse --show-toplevel)"
python3 -Bu "$project/Code/final_draft/writeup/draft_1118/simulated_discount_pricing/observed_history_weights.py" 2>/dev/null || {
    echo "Observed-history check failed. See the last completed phase above."
    exit 1
}
