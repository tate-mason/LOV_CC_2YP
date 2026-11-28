#!/bin/bash
#SBATCH --job-name=novelty_only
#SBATCH --partition=hugemem_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=300G
#SBATCH --time=3-00:00:00
#SBATCH --output=/scratch/dtm63837/Kilts_Panel/novelty_only_%j.log

set -euo pipefail
umask 077

if [[ $# -lt 2 || $# -gt 3 || ( "$1" != controlled && "$1" != no_control ) ]]; then
    echo "Usage: sbatch $0 {controlled|no_control} BASELINE_FIT_DIR [FULL_PANEL_PARQUET]" >&2
    exit 1
fi

server_root="/scratch/dtm63837/Kilts_Panel"
project_dir="$server_root/LOV_CC_2YP"
if [[ "$(uname -s)" != Linux || ! -d "$server_root" || -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'Submit with sbatch on the research server.' >&2
    exit 1
fi

ml Python/3.12.3-GCCcore-13.3.0
python3 - "$project_dir" "$1" "$2" "${3:-}" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

project = Path(sys.argv[1])
mode = sys.argv[2]
fit_dir = Path(sys.argv[3]).resolve()
sys.path.insert(0, str(project / 'Code/privacy'))
from server_data_policy import require_data_path, require_server

require_server()
fit_path = fit_dir / 'fit.json'
require_data_path(fit_path)
settings = json.loads(fit_path.read_text())['settings']
panel = sys.argv[4] or settings.get('panel')
if not panel:
    raise SystemExit('Baseline fit has no panel path. Supply FULL_PANEL_PARQUET.')

output = fit_dir.parent / f"novelty_only_{mode}_{os.environ['SLURM_JOB_ID']}"
require_data_path(output)
command = [
    sys.executable, str(project / 'Code/final_simple/experiments/estimate.py'),
    '--spec', 'novelty_only', '--observation-mode', 'observed_panel',
    '--output', str(output),
]
for name, value in [('sample', settings['sample']), ('flavors', settings['flavors']), ('panel', panel)]:
    path = Path(value).resolve()
    require_data_path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    command.extend([f'--{name}', str(path)])

for name in ('first_year', 'last_year', 'capacity', 'flavor_spec', 'draws', 'starts', 'maxiter', 'seed'):
    if settings.get(name) is not None:
        command.extend(['--' + name.replace('_', '-'), str(settings[name])])
if mode == 'no_control':
    command.append('--no-price-control')

print(f'Running novelty-only estimation ({mode}). Output: {output}', flush=True)
subprocess.run(command, check=True)
PY
