"""Pricing. Optimize a common or separate nonnegative yogurt price by history."""
import json
import math
from pathlib import Path
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp


# === 1. Maximize on a bounded price interval, including the endpoints === #

def golden_maximum(function, lo, hi):
    ratio = (math.sqrt(5)-1)/2
    left, right = hi-ratio*(hi-lo), lo+ratio*(hi-lo)
    fl, fr = function(left), function(right)
    for _ in range(100):
        if hi-lo <= 1e-10*(1+abs(left)+abs(right)):
            break
        if fl > fr:
            hi, right, fr = right, left, fl
            left = hi-ratio*(hi-lo)
            fl = function(left)
        else:
            lo, left, fl = left, right, fr
            right = lo+ratio*(hi-lo)
            fr = function(right)
    return (left, fl) if fl > fr else (right, fr)

def scalar_maximum(function, bounds, points=161):
    """Search every grid-local maximum, including boundaries (mixtures may multimode)."""
    grid = np.linspace(*bounds, points)
    # Supply objectives support array evaluation; profiles are scalar functions.
    try:
        values = np.asarray(function(grid))
        if values.shape != grid.shape:
            raise ValueError("Scalar objective")
    except (ValueError, TypeError):
        values = np.array([function(x) for x in grid])
    candidates = [(values[0], grid[0]), (values[-1], grid[-1])]
    for i in range(1, points - 1):
        if values[i] >= max(values[i - 1], values[i + 1]) and values[i] > min(values[i - 1], values[i + 1]):
            price, value = golden_maximum(function, grid[i - 1], grid[i + 1])
            candidates.append((value, price))
    value, price = max(candidates)
    return float(price), float(value)

# === 2. Solve terminal offers, then optimize the introductory offer === #

def solve_distribution(gamma, weights, h0, alpha, beta, delta, price_floor=0.):
    """Fixed-belief terminal offers; persistent-type introductory objective.

    No posterior updating occurs after either outcome. Terminal offers maximize
    revenue under the unchanged input distribution. The introductory decision
    integrates each persistent type's probability times its continuation revenue.
    """
    g, mass = np.asarray(gamma, float), np.asarray(weights, float)
    if (g.ndim != 1 or mass.shape != g.shape or len(g) == 0
            or not np.isfinite(g).all() or not np.isfinite(mass).all()
            or (mass <= 0).any() or not np.isclose(mass.sum(), 1.)
            or h0 not in ['j', '0'] or alpha >= 0 or not 0 <= delta <= 1
            or not np.isfinite([alpha, beta, delta]).all()
            or (price_floor is not None and (not np.isfinite(price_floor) or price_floor < 0))):
        raise ValueError('Need finite types, positive normalized weights and valid pricing parameters.')
    scale = (30+abs(beta)+np.max(abs(g)))/abs(alpha)
    def share(p, h):
        return expit(beta+alpha*p+(-g if h == 'j' else g))
    terminal_floor = 0. if price_floor is None else price_floor
    scale = max(scale, terminal_floor+1.)
    terminal = [scalar_maximum(lambda p: p*float(mass@share(p, h)), (terminal_floor, scale))
                for h in ['j', '0']]
    pj, p0 = terminal[0][0], terminal[1][0]
    rj, r0 = pj*share(pj, 'j'), p0*share(p0, '0')
    def objective(p):
        q = share(p, h0)
        return float(mass@(p*q+delta*(q*rj+(1-q)*r0)))
    lower = -scale if price_floor is None else price_floor
    wider_lower = -2*scale if price_floor is None else price_floor
    p1, value = scalar_maximum(objective, (lower, scale))
    _, wide = scalar_maximum(objective, (wider_lower, 2*scale), 321)
    np.testing.assert_allclose(value, wide, atol=1e-7)
    q = share(p1, h0)
    derivative = float(mass@(q+alpha*q*(1-q)*(p1+delta*(rj-r0))))
    at_floor = price_floor is not None and abs(p1-price_floor) < 1e-7
    kkt_residual = max(derivative,0.) if at_floor else abs(derivative)
    return dict(p1=p1, p2j=pj, p20=p0, objective=value,
                first_order_residual=derivative,
                kkt_residual=kkt_residual, at_price_floor=at_floor)


# === 3. Compute flavored choices and welfare with fixed alpha and beta === #

def probabilities(prices, gamma, h0, alpha, beta):
    gamma = np.asarray(gamma)
    u = np.asarray(beta)+alpha*np.asarray(prices)+(-gamma if h0 == 'j' else gamma)[..., None]
    u = np.concatenate([u, np.zeros((*u.shape[:-1], 1))], axis=-1)
    return np.exp(u-logsumexp(u, axis=-1, keepdims=True))


def outcomes(gamma, h0, alpha, beta, delta, p1, p2j, p20):
    gamma = np.asarray(gamma)
    probability1 = probabilities(p1, gamma, h0, alpha, beta)
    probabilityj = probabilities(p2j, gamma, 'j', alpha, beta)
    probability0 = probabilities(p20, gamma, '0', alpha, beta)
    q1 = probability1[..., :3].sum(axis=-1)
    any_yogurt = q1
    revenue1 = probability1[..., :3]@np.asarray(p1)
    rj = probabilityj[..., :3]@np.asarray(p2j)
    r0 = probability0[..., :3]@np.asarray(p20)
    revenue = revenue1+delta*(any_yogurt*rj+(1-any_yogurt)*r0)
    def surplus(prices, history):
        vj = np.broadcast_to(np.asarray(beta)+alpha*np.asarray(prices), (*gamma.shape, 3)).copy()
        if history == '0':
            vj += gamma[..., None]
        v0 = gamma if history == 'j' else np.zeros_like(gamma)
        return logsumexp(np.concatenate([vj, v0[..., None]], axis=-1), axis=-1)/(-alpha)
    cs1 = surplus(p1, h0)
    cs2 = any_yogurt*surplus(p2j, 'j')+(1-any_yogurt)*surplus(p20, '0')
    cs = cs1+delta*cs2
    return dict(revenue=revenue, consumer_surplus=cs, total_welfare=cs+revenue,
                revenue1=revenue1, revenue2=any_yogurt*rj+(1-any_yogurt)*r0,
                consumer_surplus1=cs1, consumer_surplus2=cs2,
                quantity1=q1, purchase_week1=any_yogurt,
                quantity2=any_yogurt*probabilityj[..., :3].sum(axis=-1)
                    +(1-any_yogurt)*probability0[..., :3].sum(axis=-1))


def solve(gamma, weights, h0, alpha, beta, delta=1., mode='common_price', price_floor=0.):
    """Exact common-markup reduction, with separate-price FOC certification.

    One owner, common fixed alpha, equal zero costs, and category-only transitions
    imply equal prices across flavors even when three independent prices are
    permitted. For any inclusive value, a common price maximizes conditional
    revenue (the difference is a KL divergence). Thus the scalar reduction is
    also the global solution of the unrestricted three-price problem.
    """
    if mode not in ['common_price', 'separate_flavor_prices']:
        raise ValueError('Unknown pricing mode.')
    beta = np.asarray(beta, float)
    if beta.shape != (3,) or not np.isfinite(beta).all():
        raise ValueError('Need three finite flavor intercepts.')
    gamma, weights = np.asarray(gamma,float), np.asarray(weights,float)
    if (gamma.ndim != 1 or gamma.shape != weights.shape or not len(gamma)
            or not np.isfinite(gamma).all() or not np.isfinite(weights).all()
            or (weights <= 0).any() or not np.isclose(weights.sum(),1)
            or alpha >= 0 or not np.isfinite(alpha) or h0 not in ['j','0']
            or not 0 <= delta <= 1):
        raise ValueError('Invalid pricing distribution or parameters.')
    effective_beta = float(logsumexp(beta))
    result=solve_distribution(gamma,weights,h0,alpha,effective_beta,delta,price_floor)
    for key in ['p1', 'p2j', 'p20']:
        result[key] = np.full(3, result[key])
    full = outcomes(gamma, h0, alpha, beta, delta,
                    result['p1'], result['p2j'], result['p20'])
    result['reported_revenue'] = float(weights @ full['revenue'])
    np.testing.assert_allclose(result['objective'], result['reported_revenue'], atol=1e-10)
    # All three unconstrained first-price derivatives must vanish, not just
    # their sum along a common-price direction.
    epsilon = 1e-5
    derivatives = []
    for j in range(3):
        bump = np.zeros(3); bump[j] = epsilon
        plus = outcomes(gamma, h0, alpha, beta, delta,
                        result['p1']+bump, result['p2j'], result['p20'])
        minus = outcomes(gamma, h0, alpha, beta, delta,
                         result['p1']-bump, result['p2j'], result['p20'])
        derivatives.append(float(np.asarray(weights)@(plus['revenue']-minus['revenue']))/(2*epsilon))
    gradients=np.asarray(derivatives)
    result['flavor_first_order_residual'] = float(np.max(np.where(
        result['p1'] <= (price_floor if price_floor is not None else -np.inf)+1e-7,
        np.maximum(gradients,0.),np.abs(gradients))))
    result['flavor_first_derivatives'] = gradients
    result['mode'] = mode
    result['effective_beta'] = effective_beta
    return result


# === 4. Integrate over gamma quintiles and write separate price reports === #

def percentage(new, baseline):
    return np.nan if abs(baseline) <= 1e-12 else 100*(new-baseline)/abs(baseline)


def price_yogurt(output, estimates, audit):
    output = Path(output)
    if estimates["at_bound"].any():
        raise ValueError("Review boundary estimates before using them for pricing.")
    output.mkdir(parents=True)
    p = estimates.set_index("parameter")["estimate"]
    price_floor = 0.
    alpha = -float(np.exp(p.mu_log_minus_alpha+.5*p.sd_log_minus_alpha**2))
    beta = p.inside_constant+np.array([0.,p.beta_berry,p.beta_plain])
    flavor_names = ['other','berry','plain']
    x,w = np.polynomial.legendre.leggauss(21)
    # Map Gauss–Legendre nodes into five equal-probability intervals.
    probability = ((np.arange(5)[:, None] + (x + 1) / 2) / 5).ravel()
    gamma = np.array([NormalDist(p.mean_novelty,p.sd_novelty).inv_cdf(float(u)) for u in probability])
    mass = np.tile(w/10,5)
    bins = np.repeat(np.arange(1,6),21)
    pd.DataFrame(dict(gamma=gamma,weight=mass,quintile=bins,
                     original_population_percentile=100*probability)).to_csv(
                         output/'gamma_distribution.csv',index=False)
    initial_total = audit['initial_inside']+audit['initial_outside']
    if initial_total != audit['fitted_households'] or initial_total <= 0:
        raise ValueError('Initial counts do not match the fitted sample.')
    state_weights = {'j':audit['initial_inside']/initial_total,'0':audit['initial_outside']/initial_total}
    all_summaries = []
    all_policy = []
    for mode,mode_title in [('common_price','One common yogurt price'),
                            ('separate_flavor_prices','Separate flavor prices')]:
        folder = output/mode;folder.mkdir(exist_ok=True)
        policy_rows, summary, checks = [],[],[]
        for h0 in ['j','0']:
            uniform = solve(gamma,mass,h0,alpha,beta,mode=mode,price_floor=price_floor)
            checks.append(dict(h0=h0,regime='Uniform',group='population',
                objective=uniform['objective'],revenue=uniform['reported_revenue'],
                residual=uniform['flavor_first_order_residual']))
            for k in range(1,6):
                selected = bins==k
                conditional = mass[selected]/mass[selected].sum()
                informed = solve(gamma[selected],conditional,h0,alpha,beta,mode=mode,price_floor=price_floor)
                checks.append(dict(h0=h0,regime='Informed',group=f'Q{k}',
                    objective=informed['objective'],revenue=informed['reported_revenue'],
                    residual=informed['flavor_first_order_residual']))
                for regime,policy in [('Uniform',uniform),('Informed',informed)]:
                    result = outcomes(gamma[selected],h0,alpha,beta,1.,
                        policy['p1'],policy['p2j'],policy['p20'])
                    summary.append(dict(mode=mode,h0=h0,regime=regime,quintile=k,
                        population_mass=.2,
                        **{metric:float(conditional@value) for metric,value in result.items()}))
                    for j,flavor in enumerate(flavor_names):
                        policy_rows.append(dict(mode=mode,h0=h0,regime=regime,quintile=k,
                            flavor=flavor,p1=policy['p1'][j],p2_after_yogurt=policy['p2j'][j],
                            p2_after_no_yogurt=policy['p20'][j]))
        policy = pd.DataFrame(policy_rows)
        data = pd.DataFrame(summary)
        check = pd.DataFrame(checks)
        np.testing.assert_allclose(check.objective,check.revenue,atol=1e-10)
        if check.residual.abs().max()>1e-6:
            raise ValueError('Flavor-price first-order check failed.')
        check.to_csv(folder/'solver_diagnostics.csv',index=False)
        policy.to_csv(folder/'price_policies.csv',index=False)
        data.to_csv(folder/'quintile_outcomes.csv',index=False)
        all_summaries.append(data);all_policy.append(policy)
        changes=[]
        metrics=[('consumer_surplus','CS'),('revenue','Revenue'),('total_welfare','Total welfare')]
        for (h0,k),part in data.groupby(['h0','quintile']):
            r=part.set_index('regime')
            changes.append(dict(h0=h0,quintile=k,**{
                metric+'_pct_change':percentage(r.loc['Informed',metric],r.loc['Uniform',metric])
                for metric,_ in metrics}))
        changes=pd.DataFrame(changes)
        changes.to_csv(folder/'welfare_revenue_percentage_changes.csv', index=False, na_rep='undefined')
        with PdfPages(folder/'pricing_results.pdf') as packet:
            plot_flavors=['other'] if mode=='common_price' else flavor_names
            for flavor in plot_flavors:
                fig,axes=plt.subplots(2,2,figsize=(11,8),sharey=True,layout='constrained')
                fig.suptitle(mode_title+(' / '+flavor if mode!='common_price' else ''),fontsize=15)
                for ax,(h0,key,label) in zip(axes.ravel(),[
                        ('j','p1','Period 1: initially yogurt'),('0','p1','Period 1: initially no yogurt'),
                        ('j','p2_after_yogurt','Period 2: after yogurt'),
                        ('j','p2_after_no_yogurt','Period 2: after no yogurt')]):
                    for regime,color,offset,marker in [('Uniform','#555555',-.08,'D'),('Informed','#2E6896',.08,'o')]:
                        part=policy[(policy.h0==h0)&(policy.flavor==flavor)&(policy.regime==regime)].sort_values('quintile')
                        ax.scatter(part.quintile+offset,part[key],color=color,marker=marker,label=regime)
                    ax.set(title=label,xticks=range(1,6),xticklabels=[f'Q{k}' for k in range(1,6)],
                           xlabel='Category-switching gamma quintile',ylabel='Optimized price ($)')
                    ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
                if price_floor is not None:
                    display=policy[policy.flavor==flavor][['p1','p2_after_yogurt','p2_after_no_yogurt']]
                    axes[0,0].set_ylim(price_floor,max(float(display.max().max())*1.08,price_floor+.1))
                fig.supxlabel('Observed shopping weeks, including no yogurt. No learning; fixed empirical alpha and flavor tastes.',fontsize=9)
                stem='prices' if mode=='common_price' else 'prices_'+flavor
                fig.savefig(folder/(stem+'.png'),dpi=180,bbox_inches='tight')
                packet.savefig(fig);plt.close(fig)
            fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
            fig.suptitle(mode_title+' — Informed versus Uniform',fontsize=15)
            for row_axes,h0 in zip(axes,['j','0']):
                part=changes[changes.h0==h0].sort_values('quintile')
                for ax,(metric,label) in zip(row_axes,metrics):
                    ax.axhline(0,color='#555555',label='Uniform',linewidth=.8)
                    ax.bar(part.quintile,part[metric+'_pct_change'],color='#2E6896',label='Informed')
                    ax.set(title=label+' / initially '+('yogurt' if h0=='j' else 'no yogurt'),
                           xticks=range(1,6),xlabel='Gamma quintile',ylabel='Change / |Uniform baseline| (%)')
                    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100));ax.legend(fontsize=8)
            packet.savefig(fig);fig.savefig(folder/'welfare_revenue_changes.png',dpi=180,bbox_inches='tight');plt.close(fig)
        combined=[]
        for regime,part in data.groupby('regime'):
            weights=part.h0.map(state_weights).to_numpy()*.2
            combined.append(dict(regime=regime,**{metric:float(weights@part[metric]) for metric,_ in metrics}))
        combined=pd.DataFrame(combined).set_index('regime')
        combined.to_csv(folder/'observed_initialization_outcomes.csv')
        pd.DataFrame([dict(metric=metric,change_pct=percentage(combined.loc['Informed',metric],
            combined.loc['Uniform',metric])) for metric,_ in metrics]).to_csv(
                folder/'observed_initialization_percentage_changes.csv', index=False, na_rep='undefined')
        contributions=data[['h0','regime','quintile','revenue']].copy()
        contributions['weighted_revenue']=.2*contributions.revenue
        contributions['share_of_total_revenue_pct']=100*contributions.weighted_revenue/contributions.groupby(
            ['h0','regime']).weighted_revenue.transform('sum')
        contributions.to_csv(folder/'revenue_contributions.csv',index=False)
    common,separate=all_policy
    maximum_difference = 0.
    for key in ['p1','p2_after_yogurt','p2_after_no_yogurt']:
        np.testing.assert_allclose(common[key],separate[key],atol=1e-9)
        maximum_difference = max(maximum_difference,float(np.max(np.abs(common[key]-separate[key]))))
    pd.DataFrame([dict(price_structure='common and separate',maximum_price_difference=maximum_difference,
        reason='one owner; fixed common alpha; zero equal costs; category-only transitions')]).to_csv(
            output/'price_structure_comparison.csv',index=False)
    settings = {"alpha": alpha, "beta_by_flavor": dict(zip(flavor_names, beta.tolist())),
                "gamma_mean": float(p.mean_novelty), "gamma_sd": float(p.sd_novelty),
                "initial_history_weights": state_weights, "price_floor": price_floor,
                "discount_factor": 1., "marginal_cost": 0., "learning": False}
    (output / "pricing_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
