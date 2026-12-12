"""Separate server-only demand variants. Does not alter baseline estimation or pricing."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'demand'))
sys.path.insert(0, str(ROOT.parents[1]/'Code/privacy'))
from server_data_policy import server_only, require_data_path
import estimation as base
from flavor_specs import categories
from demand_models import SPECS, names, draws, objective, alpha_moments


@server_only
def run(args, *, resolved_flavors=None, validate_inputs=None, diagnostics=None):
    for path in [args.sample, args.flavors, args.output]:
        require_data_path(path)
    if args.panel is not None:
        require_data_path(args.panel)
    if args.output.exists():
        raise FileExistsError('Choose a new output directory')
    if args.starts < 1 or args.maxiter < 1 or args.capacity < 1:
        raise ValueError('Need positive starts, iterations and capacity')
    flavors = categories(args.flavor_spec)
    base.FLAVORS[:] = flavors
    settings = SimpleNamespace(**vars(args), products_extra=None, max_households=None,
        household_dma_column='dma_cd', habit_weight=0. if args.spec == 'novelty_only' else .7,
        stock_measure=base.DEFAULT_STOCK_MEASURE, stock_retention=base.DEFAULT_STOCK_RETENTION)
    # Price controls are reconstructed in memory; no research inputs are exported.
    settings.price_instrument = args.price_instrument = base.DEFAULT_PRICE_INSTRUMENT
    frame = base.prepare_data(settings, resolved_flavors=resolved_flavors)
    first_stage = None
    if not args.no_price_control:
        if getattr(args, "quarter_week_of_quarter_fe", False):
            print('Price-control first stage: DMA, year-quarter and week-of-quarter effects, plus novelty controls.',
                  flush=True)
        elif getattr(args, "quarterly_first_stage_fe", False):
            print('Price-control first stage: DMA and calendar year-quarter fixed effects, plus novelty controls.',
                  flush=True)
        frame, first_stage = base.add_price_controls(frame)
    data = base.make_arrays(frame, args.capacity)
    if validate_inputs is not None:
        validate_inputs(frame, data, first_stage)
    parameters = names(args.spec, flavors, data['control'])
    integration = draws(args.draws, args.seed, args.spec, flavors)
    bounds = []
    for parameter in parameters:
        if parameter.startswith('sd_'):
            bounds.append((0., 3.))
        elif parameter == 'mu_log_minus_alpha':
            bounds.append((-6., 3.))
        else:
            bounds.append((-20., 20.))

    # Start standard deviations above zero, where their gradient can move.
    first_start = np.array([.3 if name.startswith('sd_') else 0. for name in parameters])
    lower_bounds, upper_bounds = np.asarray(bounds).T
    rng = np.random.default_rng(args.seed + 1)
    fits = []
    for start_index in range(args.starts):
        initial = first_start
        if start_index > 0:
            jitter = rng.normal(0, .5, len(first_start))
            initial = np.clip(first_start + jitter, lower_bounds, upper_bounds)

        # args supplies the remaining arguments to objective after the parameters.
        # With jac=True, SciPy expects (objective value, gradient) from one call.
        fit = minimize(
            objective,
            initial,
            args=(data, integration, args.spec, flavors),
            jac=True,
            method='L-BFGS-B',
            bounds=bounds,
            options=dict(maxiter=args.maxiter, ftol=1e-10, gtol=1e-6),
        )
        fits.append(fit)
        total_nll = fit.fun * data['n_households']
        print(f'Start {start_index + 1}: converged={fit.success}; NLL={total_nll:.6f}', flush=True)

    converged = [fit for fit in fits if fit.success]
    best = min(converged or fits, key=lambda fit: fit.fun)
    args.output.mkdir(parents=True)
    table = pd.DataFrame(dict(parameter=parameters, estimate=best.x,
        at_bound=[min(abs(v-lo),abs(v-hi)) < 1e-4 for v,(lo,hi) in zip(best.x,bounds)]))
    table.to_csv(args.output/'point_estimates.csv',index=False)
    inference = dict(status='not run: fit did not converge')
    if best.success:
        errors,inference = base.hessian_standard_errors(best.x,
            lambda t:objective(t,data,integration,args.spec,flavors)[1],
            data['n_households'],bounds,parameters,args.output)
        if errors is not None:
            table = table.merge(errors,on='parameter',validate='one_to_one')
    table.to_csv(args.output/'estimates.csv',index=False)
    pd.DataFrame([alpha_moments(dict(zip(parameters, best.x)))]).to_csv(
        args.output/'transformed_alpha.csv', index=False)
    if first_stage is not None:
        first_stage.to_csv(args.output/'first_stage.csv',index=False)
    metadata = dict(spec=args.spec, flavors=flavors, converged=bool(best.success),
        nll=float(best.fun*data['n_households']), households=data['n_households'], weeks=len(frame),
        habit=args.spec != 'novelty_only', alpha='common' if args.spec == 'random_beta_common_alpha' else 'lognormal',
        beta='independent normal for every flavor' if args.spec == 'random_beta_common_alpha' else 'common',
        gamma='heterogeneous normal novelty', inference=inference,
        settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    (args.output/'fit.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if diagnostics is not None:
        diagnostics.update(message=str(best.message), starts=[
            dict(converged=bool(f.success), status=int(f.status), message=str(f.message),
                 iterations=int(f.nit), evaluations=int(f.nfev),
                 nll=float(f.fun*data['n_households']))
            for f in fits])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',choices=SPECS,required=True)
    for name in ['sample','flavors','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--panel',type=Path)
    p.add_argument('--flavor-spec',choices=['three','five'],default='three')
    p.add_argument('--observation-mode',choices=['observed_panel','purchase_weeks'],default='observed_panel')
    p.add_argument('--novelty-measure',choices=['previous_share','last_purchase_share'],default='previous_share')
    p.add_argument('--first-year',type=int,default=2006)
    p.add_argument('--last-year',type=int,default=2015)
    p.add_argument('--capacity',type=int,default=7)
    p.add_argument('--draws',type=int,default=128)
    p.add_argument('--starts',type=int,default=3)
    p.add_argument('--maxiter',type=int,default=600)
    p.add_argument('--seed',type=int,default=306)
    first_stage_time = p.add_mutually_exclusive_group()
    first_stage_time.add_argument('--quarterly-first-stage-fe', action='store_true',
                   help='Use calendar year-quarter fixed effects in the price-control first stage.')
    first_stage_time.add_argument('--quarter-week-of-quarter-fe', action='store_true',
                                  help='Use year-quarter and recurring week-of-quarter first-stage effects.')
    p.add_argument('--no-price-control',action='store_true')
    run(p.parse_args())
