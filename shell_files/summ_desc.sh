#!/bin/bash
#SBATCH --job-name=summCols # Job name (testBowtie2)
#SBATCH --partition=hugemem_p   # Partition name (batch, highmem_p, or gpu_p)
#SBATCH --nodes=1           # Number of compute nodes for resources to be spread out over (increase only if using MPI enabled software)
#SBATCH --ntasks=1          # 1 task (process) for below commands
#SBATCH --cpus-per-task=8   # CPU core count per task, by default 1 CPU core per task
#SBATCH --mem=500G          # Memory per node (4GB); by default using M as unit
#SBATCH --time=6:00:00      # Time limit hrs:min:sec or days-hours:minutes:seconds
#SBATCH --output=%x_%j.txt  # Standard output log, e.g., testBowtie2_12345.out
#SBATCH --mail-user=dtm63837@uga.edu    # Where to send mail
#SBATCH --mail-type=END,FAIL            # Mail events (BEGIN, END, FAIL, ALL)

# Refuse empirical execution on this computer, even with local path overrides.
server_root=/scratch/dtm63837/Kilts_Panel
if [[ "$(uname -s)" != "Linux" || ! -d "$server_root" || -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit with sbatch on the research server. Copy back aggregate results only." >&2
    exit 1
fi

set -euo pipefail
umask 077
ml Python/3.13.5-GCCcore-14.3.0 # Load Python
export MPLBACKEND=Agg
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-1}"

# Install only the dependencies used by the summary workflow.
python3 -m pip install -q 'polars>=2.0' numpy pandas pyarrow matplotlib jinja2

data_dir="$server_root/Data"
script="$server_root/LOV_CC_2YP/Code/final_draft/data_code/summ_stats.py"
output=$(mktemp -d "$data_dir/summary_audit_${SLURM_JOB_ID}.XXXXXX")
printf 'Summary output directory: %s\n' "$output"

python3 -B -u "$script" \
    --data-dir "$data_dir" \
    --output "$output" \
    --first-year 2006 --last-year 2015 \
    --household-batches 16 \
    --summaries-only

# Build a portable archive from an explicit list of aggregate outputs.
bundle="$output/summary_aggregates.tar.gz"
tar -czf "$bundle" -C "$output" \
    full_panel_vs_yogurt.tex \
    summary_sample_flow.csv \
    observed_shopping_week_transitions.csv \
    observed_shopping_week_audit.csv \
    flavor_mapping_audit.csv \
    flavor_shares.pdf \
    flavor_hhi_histogram.pdf \
    aggregated_flavors/flavor_transitions.pdf \
    full_panel_head_age.tex full_panel_income.tex \
    full_panel_race_original.tex full_panel_hispanic_origin.tex \
    repeat_yogurt_shopping_head_age.tex repeat_yogurt_shopping_income.tex \
    repeat_yogurt_shopping_race_original.tex repeat_yogurt_shopping_hispanic_origin.tex
printf 'Aggregate archive to copy back: %s\n' "$bundle"
