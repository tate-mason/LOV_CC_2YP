"""Recover observed-information SEs from a completed category refit on Sapelo."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
DRAFT = HERE.parent
CODE = HERE.parents[3]
sys.path[:0] = [str(CODE / name) for name in ('privacy', 'final_simple', 'final_simple/server')]
sys.path.insert(0, str(DRAFT / 'appendix'))
from server_data_policy import require_data_path, require_server
from demand.category_switching import FLAVORS, PARAMETERS, draws, objective


def table_rows(theta, covariance):
    """Match Table 3's reported coefficients, including transformed alpha."""
    b0, berry, plain, mu, sd, mg, sg = theta
    mean_alpha = -np.exp(mu + .5 * sd**2)
    variance_factor = np.expm1(sd**2)
    sd_alpha = -mean_alpha * np.sqrt(variance_factor)
    gradient_mean = np.array([mean_alpha, sd * mean_alpha])
    gradient_sd = np.array([sd_alpha, sd * sd_alpha * (2 + 1 / variance_factor)])
    alpha_cov = covariance[3:5, 3:5]
    se_mean, se_sd = [np.sqrt(g @ alpha_cov @ g) for g in (gradient_mean, gradient_sd)]
    errors = np.sqrt(np.diag(covariance))
    return [
        ('Inside constant (other yogurt)', b0, errors[0]),
        ('Berry increment', berry, errors[1]),
        ('Plain increment', plain, errors[2]),
        (r'Mean price sensitivity ($E[\alpha_i]$)', mean_alpha, se_mean),
        (r'Mean of switching utility $\gamma_i$', mg, errors[5]),
        (r'SD of switching utility $\gamma_i$', sg, errors[6]),
        (r'SD of price sensitivity ($\operatorname{SD}(\alpha_i)$)', sd_alpha, se_sd),
    ]


def main():
    require_server()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--category-results', type=Path, required=True)
    parser.add_argument('--fit-dir', type=Path, required=True)
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--flavors', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive.')
    for path in (args.category_results, args.fit_dir, args.sample, args.flavors, args.panel, args.output):
        require_data_path(path)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    os.environ.setdefault('MPLCONFIGDIR', str(args.output / 'matplotlib_cache'))

    from build_observed_discount_results import write_table
    from demand.estimation import observed_covariance
    from demand.parallel_score import parallel_objective
    from run_category_switching import prepare

    fit = json.loads((args.category_results/'fit_summary.json').read_text())
    prior_hash = hashlib.sha256((args.fit_dir/'point_estimates.csv').read_bytes()).hexdigest()
    mapping_hash = hashlib.sha256(args.flavors.read_bytes()).hexdigest()
    if (fit['model'] != 'category_switching_with_flavor_tastes' or not fit['converged']
            or fit['habit'] or fit['price_control'] or fit['flavors'] != FLAVORS
            or not fit['refit_on_rebuilt_sample'] or fit['input_parameter_sha256'] != prior_hash
            or fit['flavor_mapping_sha256'] != mapping_hash):
        raise ValueError('The fit, prior estimate provenance, or corrected flavor mapping does not match.')
    point_path = args.category_results/'point_estimates.csv'
    points = pd.read_csv(point_path).set_index('parameter', verify_integrity=True).loc[PARAMETERS]
    theta = points.estimate.to_numpy()
    if points.at_bound.any() or not np.isfinite(theta).all():
        raise ValueError('The category refit contains invalid or boundary estimates.')
    settings = json.loads((args.fit_dir/'fit.json').read_text())['settings']
    settings.update(sample=args.sample, flavors=args.flavors, panel=args.panel,
                    household_dma_column='dma_cd')
    data, audit = prepare(SimpleNamespace(**settings), FLAVORS)
    if audit != json.loads((args.category_results/'sample_audit.json').read_text()):
        raise ValueError('Reconstructed estimation sample does not match the saved audit.')
    integration = draws(fit['draws'], fit['seed'])
    adapter = SimpleNamespace(demand_objective_gradient=lambda t,d,z,m,household=False:
                              objective(t,d,z,household=household))
    n = data['n_households']
    bounds = [(-20,20),(-20,20),(-20,20),(-6,3),(0,3),(-20,20),(0,3)]
    with parallel_objective(adapter, data, args.workers):
        def score(t):
            return adapter.demand_objective_gradient(t, data, integration, None)
        nll, gradient = score(theta)
        if (not np.isclose(nll*n, fit['nll'], rtol=1e-10, atol=1e-6)
                or not np.isclose(np.max(np.abs(gradient)), fit['gradient_max'], atol=1e-9, rtol=1e-4)):
            raise ValueError('Saved likelihood or gradient does not replicate at the saved estimates.')
        print('Replicated the saved fit. Computing the observed-information covariance.', flush=True)
        covariance = observed_covariance(theta, lambda t: score(t)[1], n, bounds)

    pd.DataFrame(covariance, index=PARAMETERS, columns=PARAMETERS).to_csv(args.output/'covariance.csv')
    se = np.sqrt(np.diag(covariance))
    critical = norm.ppf(.975)
    pd.DataFrame(dict(parameter=PARAMETERS, estimate=theta, std_error=se,
                      ci_lower=theta-critical*se, ci_upper=theta+critical*se)).to_csv(
        args.output/'standard_errors.csv', index=False)
    rows = [f'{label} & {value:.4f} & {error:.4f} ' + r'\\'
            for label, value, error in table_rows(theta, covariance)]
    write_table(args.output, 'demand-estimates', rows,
                'Standard errors use observed information from the household simulated likelihood, conditional on the fixed integration draws. Standard errors for the mean and standard deviation of price sensitivity use the delta method.',
                title='Random-Coefficient Category Demand Estimates')
    metadata = dict(method='observed-information Hessian of the household simulated likelihood',
                    draw_count=fit['draws'], seed=fit['seed'], households=n,
                    scored_shopping_weeks=audit['scoring_weeks'], nll=nll*n,
                    gradient_max=float(np.max(np.abs(gradient))),
                    estimate_sha256=hashlib.sha256(point_path.read_bytes()).hexdigest(),
                    flavor_mapping_sha256=mapping_hash)
    (args.output/'inference_audit.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    main()
