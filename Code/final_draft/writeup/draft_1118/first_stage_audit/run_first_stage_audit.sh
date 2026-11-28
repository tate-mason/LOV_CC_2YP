#!/bin/bash
#SBATCH --job-name=first_stage_audit
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --time=8:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/first_stage_audit_%j.log

set -euo pipefail
umask 077
if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch $0 CONTROLLED_NOVELTY_ONLY_FIT_DIR [--donor-map SERVER_CSV]" >&2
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
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
script="$server_root/LOV_CC_2YP/Code/final_draft/writeup/draft_1118/first_stage_audit/first_stage_audit.py"
python3 -B -u "$script" --fit-dir "$fit_dir" --output "$fit_dir/first_stage_audit_$SLURM_JOB_ID" "$@"
