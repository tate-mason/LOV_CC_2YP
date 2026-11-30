#!/bin/bash
#SBATCH --job-name=demand_sample_table
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=300G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/demand_sample_table_%j.log

set -eo pipefail
umask 077
if [[ "$(uname -s)" != Linux || -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this job with sbatch on Sapelo."
    exit 1
fi
root=/scratch/dtm63837/Kilts_Panel
if [[ $# == 0 ]]; then
    fit="$root/novelty_corrected_mapping_controlled"
    reference="$root/rebuilds/run_49942107/data/summary_outputs/recovered_flavor_reference.csv"
    if [[ ! -f "$reference" ]]; then
        reference="$root/nielsen_extracts/nielsen_extracts/RMS/Reference_Documentation/2006-2020_Documentation/Latest_Flavor_2010.csv"
    fi
    set -- "$fit" "$reference" "$fit/full_panel_vs_yogurt.tex"
elif [[ $# != 3 ]]; then
    echo "Usage: sbatch $0 [CORRECTED_FIT_DIR DESCRIPTOR_CSV NEW_OUTPUT_TEX]"
    exit 1
fi
script="$root/LOV_CC_2YP/Code/final_simple/server/estimation_sample_table.py"
if [[ ! -r "$script" ]]; then
    echo "Missing sample-table runner: $script"
    exit 1
fi
ml Python/3.12.3-GCCcore-13.3.0
export PYTHONDONTWRITEBYTECODE=1
# Library exception text can contain restricted values. The runner logs safe failures.
python3 "$script" "$@" 2>/dev/null
