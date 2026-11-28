#!/bin/bash
#SBATCH --job-name=pricing_robustness
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=300G
#SBATCH --time=3-00:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/pricing_robustness_%j.log

set -euo pipefail
umask 077
if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch $0 CONTROLLED_NOVELTY_ONLY_FIT_DIR [scenario flags]" >&2
    exit 1
fi
server_root=/scratch/dtm63837/Kilts_Panel
if [[ "$(uname -s)" != Linux || ! -d "$server_root" || -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'Submit with sbatch on the research server.' >&2
    exit 1
fi
fit_dir=$1
shift
if [[ $# -eq 0 ]]; then
    set -- --all
fi
ml Python/3.12.3-GCCcore-13.3.0
export MPLBACKEND=Agg
python3 -B -u "$server_root/LOV_CC_2YP/Code/final_draft/writeup/draft_1118/appendix/robustness_pricing.py" \
    --fit-dir "$fit_dir" --output "$fit_dir/appendix_robustness_$SLURM_JOB_ID" "$@"
