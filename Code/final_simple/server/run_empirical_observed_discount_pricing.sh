#!/bin/bash
#SBATCH --job-name=observed_discount
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=300G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/observed_discount_%j.log

set -euo pipefail
umask 077

if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && "$2" != "--multinomial" ) ]]; then
    echo "Usage: sbatch $0 CONVERGED_NOVELTY_ONLY_FIT_DIR [--multinomial]" >&2
    exit 1
fi

server_root="/scratch/dtm63837/Kilts_Panel"
project_dir="$server_root/LOV_CC_2YP"
if [[ "$(uname -s)" != Linux || ! -d "$server_root" || -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'Submit with sbatch on the research server.' >&2
    exit 1
fi

ml Python/3.12.3-GCCcore-13.3.0
python3 -u - "$project_dir" "$@" <<'PY'
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

project = Path(sys.argv[1])
fit_dir = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(project / 'Code/privacy'))
from server_data_policy import require_data_path, require_server

require_server()
fit_path = fit_dir / 'fit.json'
estimates = fit_dir / 'point_estimates.csv'
mode = sys.argv[3:]
stem = 'observed_multinomial_pricing' if mode else 'observed_discount_pricing'
output = fit_dir / f"{stem}_{os.environ['SLURM_JOB_ID']}"
for path in (fit_path, estimates, output):
    require_data_path(path)
for path in (fit_path, estimates):
    if not path.is_file():
        raise SystemExit(f'Missing {path.name}. Pass the finished novelty-only output directory: {fit_dir}')
if output.exists():
    raise SystemExit(f'Output already exists: {output}')

fit = json.loads(fit_path.read_text())
if fit.get('spec') != 'novelty_only' or fit.get('habit') is not False or not fit.get('converged'):
    raise SystemExit('The pricing exercise requires a converged novelty-only fit.')
if fit.get('flavors') != ['other', 'berry', 'plain']:
    raise SystemExit('The pricing exercise requires the plain/berry/other fit.')
saved = fit['settings']
if saved.get('observation_mode') != 'observed_panel':
    raise SystemExit('The pricing exercise requires a fit using the observed-panel calendar.')
for key in ('sample', 'flavors', 'panel'):
    if not saved.get(key):
        raise SystemExit(f'Saved fit settings are missing the {key} path.')
    path = Path(saved[key]).resolve()
    require_data_path(path)
    if not path.is_file():
        raise SystemExit(f'Missing saved {key} file: {path}')
    saved[key] = path

sys.path.insert(0, str(project / 'Code/final_simple' / 'demand'))
sys.path.insert(0, str(project / 'Code/final_simple' / 'server'))
import estimation as base
import empirical_observed_discount_pricing as pricing

saved.setdefault("price_instrument", base.LEGACY_PRICE_INSTRUMENT)
settings = SimpleNamespace(**dict(saved, output=output, products_extra=None,
    max_households=None, household_dma_column='dma_cd', habit_weight=0.0,
    stock_measure=base.DEFAULT_STOCK_MEASURE, stock_retention=base.DEFAULT_STOCK_RETENTION))
parameters = pricing.load_estimates(estimates)
controlled = not settings.no_price_control
if controlled != ('price_control' in parameters):
    raise SystemExit('Saved price-control setting disagrees with point_estimates.csv.')
print('Reconstructing the fitted weekly sample in memory.', flush=True)
frame = base.prepare_data(settings)
if controlled:
    frame, _ = base.add_price_controls(frame)
if len(frame) != fit['weeks'] or frame['household_code'].nunique() != fit['households']:
    raise SystemExit('Reconstructed household/week totals differ from the saved fit.')

pricing.main(['--estimates', str(estimates), '--output', str(output),
              '--capacity', str(settings.capacity), *mode], weekly_frame=frame)
PY
