"""Render manuscript assets from exported estimates and aggregate pricing results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import roots_hermitenorm
from scipy.stats import norm


def save(fig, output, stem):
    for suffix in ('pdf', 'png'):
        fig.savefig(output / f'{stem}.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def write_table(output, name, rows, note, *, title=None):
    templates = Path(__file__).resolve().parents[1] / 'assets/pricing_comparison'
    filename = name + '.tex'
    template = (templates / filename).read_text()
    titles = {
        'demand-estimates': 'Random-Coefficient Demand Estimates with Price Control',
        'implied_wtp': 'Implied Willingness to Pay from Controlled Demand Estimates',
    }
    caption_start = template.index(r'\caption{') + len(r'\caption{')
    caption_end = template.index('}', caption_start)
    template = template[:caption_start] + (title or titles[name]) + template[caption_end:]
    start = template.index('\\midrule\n') + len('\\midrule\n')
    end = template.index('\\bottomrule', start)
    footer = template[end:template.index(r'\textit{Note:}')]
    (output / filename).write_text(template[:start] + '\n'.join(rows) + '\n' +
                                   footer + r'\textit{Note:} ' + note + '\n\\end{table}\n')


def update_tables(fit, output, estimates):
    keys = ['mu_log_minus_alpha', 'sd_log_minus_alpha']
    mu, sd = estimates.loc[keys, 'estimate']
    mu_se, sd_se = estimates.loc[keys, 'std_error']
    alpha = pd.read_csv(fit / 'transformed_alpha.csv').iloc[0]
    covariance = pd.read_csv(fit / 'covariance.csv', index_col=0)
    gradient = alpha.mean_alpha * np.array([1., sd])
    alpha_se = np.sqrt(gradient @ covariance.loc[keys, keys].to_numpy() @ gradient)
    coefficients = {
        'Inside constant (other yogurt)': 'inside_constant',
        'Berry increment': 'beta_berry',
        'Plain increment': 'beta_plain',
        r'Mean price sensitivity ($E[\alpha_i]$)': (alpha.mean_alpha, alpha_se),
        r'Mean of switching utility $\gamma_i$': 'mean_novelty',
        r'SD of switching utility $\gamma_i$': 'sd_novelty',
        r'SD of price sensitivity ($\operatorname{SD}(\alpha_i)$)': (alpha.population_sd_alpha, np.nan),
        'Price-control residual': 'price_control',
    }
    rows = []
    for label, value in coefficients.items():
        estimate, se = estimates.loc[value, ['estimate', 'std_error']] if isinstance(value, str) else value
        rows.append(f'{label} & {estimate:.4f} & ' + ('--' if np.isnan(se) else f'{se:.4f}') + r' \\')
    note = (rf'Absolute price sensitivity is estimated lognormally with '
            rf'$\log(-\alpha_i)\sim\mathcal{{N}}(\mu_\alpha,\sigma_\alpha^2)$, '
            rf'where $\widehat{{\mu}}_\alpha={mu:.4f}$ (std. err. {mu_se:.4f}) and '
            rf'$\widehat{{\sigma}}_\alpha={sd:.4f}$ (std. err. {sd_se:.4f}). '
            rf'The raw mean is $E[\alpha_i]=-\exp(\mu_\alpha+\sigma_\alpha^2/2)={alpha.mean_alpha:.4f}$. '
            r'Its standard error uses the delta method. Standard errors condition on the estimated first stage.')
    write_table(output, 'demand-estimates', rows, note)
    write_wtp(output, estimates)


def write_wtp(output, estimates, *, title=None):
    mu, sd = estimates.loc[['mu_log_minus_alpha', 'sd_log_minus_alpha'], 'estimate']
    inverse_mean = np.exp(-mu + sd**2/2)
    inverse_second = np.exp(-2*mu + 2*sd**2)
    nodes, weights = roots_hermitenorm(128)
    weights /= np.sqrt(2*np.pi)
    rows = []
    for key, label in [('inside_constant', r'Inside constant ($\beta_0$)'),
                       ('beta_berry', r'Berry increment ($\beta_{\mathrm{berry}}$)'),
                       ('beta_plain', r'Plain increment ($\beta_{\mathrm{plain}}$)'),
                       ('mean_novelty', r'Switching utility ($\gamma_i$)')]:
        mean = estimates.at[key, 'estimate']
        spread = estimates.at['sd_novelty', 'estimate'] if key == 'mean_novelty' else 0.
        wtp_mean = mean * inverse_mean
        wtp_sd = np.sqrt((mean**2 + spread**2)*inverse_second - wtp_mean**2)
        median = mean / np.exp(mu)
        if spread:
            def centered_cdf(value):
                return weights @ norm.cdf((value*np.exp(mu+sd*nodes)-mean)/spread) - .5
            median = brentq(centered_cdf, wtp_mean-10*wtp_sd, wtp_mean+10*wtp_sd)
        rows.append(f'{label} & {wtp_mean:.4f} & {median:.4f} & {wtp_sd:.4f}' + r' \\')
    note = (r'Dollar willingness to pay is $\mathrm{WTP}_i(\theta)=\theta_i/|\alpha_i|$. '
            r'The mean and population standard deviation integrate over the fitted heterogeneity. '
            r'For fixed coefficients, the median uses the median of $|\alpha_i|$. The switching median '
            r'integrates over the joint distribution of $\gamma_i$ and $\alpha_i$.')
    write_table(output, 'implied_wtp', rows, note, title=title)


def plot_gamma(mean, sd, output, *, title='Controlled demand fit', retain_full_distribution=False):
    central = (.0005, .9995)
    retained = (0., 1.) if retain_full_distribution else (.05, .95)
    percentiles = np.linspace(*retained, 6)
    if retain_full_distribution:
        percentiles[[0, -1]] = central  # Finite display limits; pricing includes the tails.
    cuts = norm.ppf(percentiles, mean, sd)
    shaded_title = ' · no trimming' if retain_full_distribution else ' · central 90%'
    for shaded in (False, True):
        fig, ax = plt.subplots(figsize=(7.6, 3.4), layout='constrained')
        edges = cuts if shaded else norm.ppf(central, mean, sd)
        x = np.linspace(edges[0], edges[-1], 600)
        normalizer = .90 if shaded and not retain_full_distribution else 1.
        ax.plot(x, norm.pdf(x, mean, sd) / normalizer, color='#254B62')
        if shaded:
            for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
                segment = np.linspace(lo, hi, 100)
                ax.fill_between(segment, norm.pdf(segment, mean, sd)/normalizer,
                                color='#749EAF', alpha=.30 if i % 2 else .52)
                ax.text((lo+hi)/2, .012, f'Q{i+1}', ha='center', va='bottom')
        ax.axvline(0., color='0.45', ls='--', lw=.8)
        ax.set(xlabel=r'Switching utility $\gamma_i$', ylabel='Density',
               title=title + (shaded_title if shaded else ''))
        ax.set_ylim(bottom=0)
        stem = 'untrimmed-distribution' if retain_full_distribution else 'trimmed-distribution'
        save(fig, output, stem if shaded else 'raw-distribution')


def plot_prices(discounts, output):
    labels = {'period1_if_initial_outside': 'Period one, initially outside',
              'period1_if_initial_plain': 'Period one, initially plain',
              'period2_after_outside': 'Period two, following outside',
              'period2_after_plain': 'Period two, following plain'}
    quintiles = [f'Q{i}' for i in range(1, 6)]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.2), sharex=True, sharey=True, layout='constrained')
    for ax, (decision, title) in zip(axes.flat, labels.items()):
        panel = discounts[discounts.decision == decision]
        uniform = 100 - panel.loc[panel.regime == 'common', 'discount_percent'].item()
        targeted = panel[panel.regime == 'targeted'].set_index('quintile').reindex(quintiles)
        ax.axhline(uniform, color='0.35', ls='--', label='Uniform discount')
        ax.plot(quintiles, 100-targeted.discount_percent, 'o-', color='#254B62', label='Targeted discount')
        ax.set(title=title, ylim=(0, 25))
    axes[0, 0].legend(frameon=False)
    fig.supylabel('Price (% of observed baseline price)')
    fig.supxlabel('Inferred switching quintile')
    save(fig, output, 'plain-prices')


def plot_welfare(grouped, output):
    columns = {'consumer_surplus': 'Consumer surplus', 'profit': 'Revenue', 'total_welfare': 'Total welfare'}
    quintiles = [f'Q{i}' for i in range(1, 6)]
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.4), layout='constrained')
    for axes_row, (state, title) in zip(axes, [('j', 'Initially plain'), ('0', 'Initially outside')]):
        data = grouped[grouped.initial_state == state].set_index('quintile').reindex(quintiles)
        for ax, (metric, label) in zip(axes_row, columns.items()):
            ax.bar(quintiles, data[f'pct_change_{metric}'], color='#254B62')
            ax.axhline(0, color='.4', lw=.8)
            ax.set_title(f'{label}\n{title}', fontsize=10)
            ax.set_xticks(range(len(quintiles)), [f'{q}\n{n:,}' for q, n in zip(quintiles, data.households)])
    fig.supylabel('Change relative to uniform discount (%)')
    fig.supxlabel('Inferred switching quintile and household count')
    save(fig, output, 'plain-welfare')


def write_summary(aggregate, output):
    rows = []
    for state, label in [('ALL', 'All households'), ('j', 'Initially plain'), ('0', 'Initially outside')]:
        metrics = aggregate[aggregate.initial_state == state].set_index('outcome')
        changes = [f'{metrics.at[m, "change_percent"]:+.3f}'
                   for m in ('consumer_surplus', 'profit', 'total_welfare')]
        count = metrics.households.iloc[0]
        rows.append(' & '.join([label, f'{count:,}', *changes]) + r' \\')
    table = r'''\begin{table}[htbp]
\centering\small
\caption{Percentage changes under targeted discounts relative to uniform discounts.}
\label{tab:observed-discount-summary}
\begin{tabular}{lrrrr}
\toprule
Initial state & Households & Consumer surplus & Revenue & Total welfare \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\end{table}
'''
    (output / 'discount-summary.tex').write_text(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit', type=Path)
    parser.add_argument('pricing', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    estimates = pd.read_csv(args.fit / 'estimates.csv').set_index('parameter')
    discounts = pd.read_csv(args.pricing / 'policy_discounts.csv')
    grouped = pd.read_csv(args.pricing / 'welfare_by_group.csv', dtype={'initial_state': str})
    aggregate = pd.read_csv(args.pricing / 'aggregate_summary.csv', dtype={'initial_state': str})
    args.output.mkdir(parents=True)
    update_tables(args.fit, args.output, estimates)
    plot_gamma(estimates.at['mean_novelty', 'estimate'], estimates.at['sd_novelty', 'estimate'], args.output)
    plot_prices(discounts, args.output)
    plot_welfare(grouped, args.output)
    write_summary(aggregate, args.output)


if __name__ == '__main__':
    main()
