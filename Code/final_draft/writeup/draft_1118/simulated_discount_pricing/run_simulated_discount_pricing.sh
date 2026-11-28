#!/bin/bash
#SBATCH --job-name=simulated_discount
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/simulated_discount_%j.log

set -euo pipefail
umask 077
if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch $0 NOVELTY_ONLY_FIT_DIR [pricing options]" >&2
    exit 1
fi
server_root=/scratch/dtm63837/Kilts_Panel
if [[ "$(uname -s)" != Linux || ! -d "$server_root" || -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'Submit with sbatch on the research server.' >&2
    exit 1
fi
fit_dir=$1
shift
ml Python/3.12.3-GCCcore-13.3.0
export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS"
script="$server_root/LOV_CC_2YP/Code/final_draft/writeup/draft_1118/simulated_discount_pricing/empirical_simulated_discount_pricing.py"
python3 -B -u "$script" --fit-dir "$fit_dir" --output "$fit_dir/simulated_discount_pricing_$SLURM_JOB_ID" "$@"
