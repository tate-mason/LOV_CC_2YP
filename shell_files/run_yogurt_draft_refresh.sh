#!/bin/bash
#SBATCH --job-name=yogurt_draft_refresh
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=500G
#SBATCH --time=3-00:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/yogurt_draft_refresh_%j.log
#SBATCH --mail-user=dtm63837@uga.edu
#SBATCH --mail-type=END,FAIL

set -eo pipefail
umask 077
server_root=/scratch/dtm63837/Kilts_Panel
if [[ "$(uname -s)" != Linux || ! -d "$server_root" || -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'Submit with sbatch on the research server.' >&2
    exit 1
fi
ml Python/3.12.3-GCCcore-13.3.0
set -u

project="$server_root/LOV_CC_2YP"
draft="$project/Code/final_draft/writeup/draft_1118"
simple="$project/Code/final_simple"
data="$server_root/rebuilds/run_49942107/data"
reference="$data/summary_outputs/recovered_flavor_reference.csv"
if [[ ! -r "$reference" ]]; then
    reference="$server_root/nielsen_extracts/nielsen_extracts/RMS/Reference_Documentation/2006-2020_Documentation/Latest_Flavor_2010.csv"
fi
for input in "$data/merged_panel.parquet" "$data/yogurt_estimation_sample.parquet" "$reference"; do
    [[ -r "$input" ]] || { printf 'Missing server input: %s\n' "$input" >&2; exit 1; }
done

work=$(mktemp -d "$server_root/rebuilds/yogurt_draft_refresh_${SLURM_JOB_ID}.XXXXXX")
summary="$work/summary"
fit="$work/fit"
pricing="$work/pricing"
exhibits="$work/draft_exhibits"
mkdir "$work/matplotlib"
export MPLCONFIGDIR="$work/matplotlib" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-8}"
printf 'Server work directory: %s\n' "$work"
python3 -m pip install -q -r "$simple/requirements.txt"

echo 'Preparing corrected summary statistics and matched sample.'
python3 -u "$project/Code/final_draft/data_code/summ_stats.py" \
    --data-dir "$data" --flavors "$reference" --output "$summary" \
    --first-year 2006 --last-year 2015 --household-batches 16

echo 'Fitting the controlled novelty model with the draft first-stage fixed effects.'
python3 -u "$simple/experiments/estimate.py" \
    --spec novelty_only --observation-mode observed_panel --flavor-spec three \
    --sample "$summary/yogurt_estimation_sample.parquet" \
    --flavors "$summary/estimation_flavor_reference.csv" --panel "$data/merged_panel.parquet" \
    --quarter-week-of-quarter-fe --first-year 2006 --last-year 2015 \
    --capacity 7 --draws 128 --starts 3 --maxiter 600 --seed 306 --output "$fit"
python3 -c 'import json, sys; from pathlib import Path; fit = json.loads(Path(sys.argv[1]).read_text()); sys.exit(0 if fit["converged"] else "Controlled novelty fit did not converge. Fit outputs remain on the server.")' "$fit/fit.json"

echo 'Running the draft discount-pricing exercise.'
python3 -u "$draft/simulated_discount_pricing/empirical_simulated_discount_pricing.py" \
    --fit-dir "$fit" --output "$pricing" --points-per-quintile 25 --price-environments 100

echo 'Rendering and packaging draft exhibits.'
python3 -u "$draft/appendix/build_corrected_draft_exhibits.py" "$summary" "$fit" "$pricing" "$exhibits"
tar --owner=0 --group=0 --numeric-owner -czf "$work/yogurt_draft_exhibits.tgz" -C "$work" draft_exhibits
printf 'Draft exhibit archive to copy back: %s\n' "$work/yogurt_draft_exhibits.tgz"
