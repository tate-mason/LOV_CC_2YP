"""Build appendix exhibits from aggregate discount robustness results."""
import numpy as np
import pandas as pd


def write_outputs(output, grouped, aggregate, policies, cutoffs, audit, *, all_scenarios):
    for name, table in (('welfare_by_quintile', grouped), ('aggregate_welfare', aggregate),
                        ('policy_discounts', policies), ('gamma_cutoffs', cutoffs),
                        ('window_audit', audit)):
        table.to_csv(output / f'{name}.csv', index=False, na_rep='undefined')
    if not all_scenarios:
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def save(fig, stem):
        fig.savefig(output / f'{stem}.pdf', bbox_inches='tight')
        fig.savefig(output / f'{stem}.png', bbox_inches='tight', dpi=180)
        plt.close(fig)

    histories = {'j': 'Initially inside', '0': 'Initially outside'}
    x = np.arange(1, 6)
    quintiles = [f'Q{i}' for i in x]
    ylabel = 'Consumer surplus change vs. common (%)'
    for stem, scenarios in (
            ('alpha_sensitivity', {'baseline': 'Fitted mean (baseline)', 'alpha_median': 'Fitted median'}),
            ('gamma_dispersion', {'gamma_0.5': '0.5× fitted SD', 'baseline': 'Fitted SD (baseline)',
                                  'gamma_1.5': '1.5× fitted SD'})):
        source = grouped[grouped['name'].isin(scenarios)]
        source.to_csv(output / f'{stem}.csv', index=False, na_rep='undefined')
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True, layout='constrained')
        for axis, (history, title) in zip(axes, histories.items()):
            for name, label in scenarios.items():
                data = source[(source['history'] == history) & (source['name'] == name)]
                series = data.set_index('quintile')['pct_change_consumer_surplus'].reindex(quintiles)
                axis.plot(x, series, marker='o', label=label)
            axis.axhline(0, color='0.4', lw=.8)
            axis.set(title=title, xlabel='Inferred switching quintile', xticks=x, xticklabels=quintiles)
        axes[0].set_ylabel(ylabel)
        axes[1].legend(frameon=False)
        save(fig, stem)

    focal_names = ['baseline', 'focal_berry', 'focal_other']
    focal_source = grouped[grouped['name'].isin(focal_names)]
    focal_source.to_csv(output / 'focal_category.csv', index=False, na_rep='undefined')
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True, sharex=True, layout='constrained')
    for i, (history, title) in enumerate(histories.items()):
        for j, focal in enumerate(('plain', 'berry', 'other')):
            axis = axes[i, j]
            data = focal_source[(focal_source['history'] == history) & (focal_source['focal'] == focal)]
            series = data.set_index('quintile')['pct_change_consumer_surplus'].reindex(quintiles)
            axis.plot(x, series, marker='o')
            axis.axhline(0, color='0.4', lw=.8)
            axis.set(title=f'{focal.title()} · {title.lower()}', xticks=x, xticklabels=quintiles)
    fig.supxlabel('Inferred switching quintile')
    fig.supylabel(ylabel)
    save(fig, 'focal_category')

    trimming = aggregate[(aggregate['history'] == 'ALL') &
                         aggregate['name'].isin(['baseline', 'trim_1', 'trim_0.8'])]
    limits = cutoffs.groupby('name').agg(gamma_low=('gamma_low', 'min'), gamma_high=('gamma_high', 'max'))
    trimming = trimming.join(limits, on='name').sort_values('retained_mass', ascending=False)
    caps = aggregate[(aggregate['history'] == 'ALL') &
                     aggregate['name'].isin(['baseline', 'cap_0.2', 'cap_0.4'])].sort_values('cap')
    focal_summary = aggregate[(aggregate['history'] != 'ALL') & aggregate['name'].isin(focal_names)]
    for name, table in (('trimming_summary', trimming), ('discount_cap_summary', caps),
                        ('focal_summary', focal_summary)):
        table.to_csv(output / f'{name}.csv', index=False, na_rep='undefined')

    baseline = aggregate[(aggregate['history'] == 'ALL') & (aggregate['name'] == 'baseline')].iloc[0]
    records = []
    for _, row in aggregate[(aggregate['history'] == 'ALL') &
                            aggregate['name'].isin(['finer_grid', 'fewer_starts'])].iterrows():
        name = row['name']
        offers = policies[policies['name'] == name]
        record = dict(scenario=name, households=row['households'],
                      all_optimizers_converged=bool(offers['converged'].all()))
        for metric in ('consumer_surplus', 'profit', 'total_welfare'):
            delta = row[f'pct_change_{metric}'] - baseline[f'pct_change_{metric}']
            record[f'{metric}_difference_pp'] = delta
        differences = [value for key, value in record.items() if key.endswith('_pp')]
        record['any_difference_exceeds_one_pp'] = any(abs(value) > 1 for value in differences)
        records.append(record)
    pd.DataFrame(records).to_csv(output / 'numerical_stability.csv', index=False, na_rep='undefined')
    for record in records:
        print(f"Numerical check: {record}", flush=True)
    if not policies['converged'].all():
        print('Some policy optimizers did not converge. See policy_discounts.csv.', flush=True)

    write_latex(output, trimming, caps, focal_summary)


def write_latex(output, trimming, caps, focal):
    assets = 'assets/appendix_robustness'
    captions = {
        'alpha_sensitivity': 'Observed-price discount exercise. Consumer surplus changes from targeting relative to the common policy, with fitted mean and median price coefficients.',
        'gamma_dispersion': 'Observed-price discount exercise. Consumer surplus changes from targeting relative to the common policy. The pre-policy posterior and quintile classification are recomputed at each dispersion.',
        'focal_category': 'Observed-price discount exercise by focal alternative. Consumer surplus changes are relative to the common policy for that alternative. All three cases use the same household windows, with valid prices for every focal category in both evaluation weeks.',
    }
    lines = []
    for name, caption in captions.items():
        lines.extend([r'\begin{figure}[htbp]', r'\centering',
                      rf'\includegraphics[width=\linewidth]{{{assets}/{name}.pdf}}',
                      rf'\caption{{{caption}}}', rf'\label{{fig:app-{name.replace("_", "-")}}}',
                      r'\end{figure}'])

    def number(value):
        return f'{value:.2f}' if np.isfinite(value) else '--'

    def table(columns, header, rows, caption, label):
        lines.extend([r'\begin{table}[htbp]', r'\centering', r'\small',
                      rf'\caption{{{caption}}}', rf'\label{{{label}}}',
                      rf'\begin{{tabular}}{{{columns}}}', r'\toprule', header + r' \\',
                      r'\midrule'])
        lines.extend(' & '.join(map(str, row)) + r' \\' for row in rows)
        lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])

    def changes(row):
        return [number(row[f'pct_change_{metric}'])
                for metric in ('consumer_surplus', 'profit', 'total_welfare')]

    def support(row):
        lower = number(row.gamma_low) if np.isfinite(row.gamma_low) else r'$-\infty$'
        upper = number(row.gamma_high) if np.isfinite(row.gamma_high) else r'$\infty$'
        return f'[{lower}, {upper}]'

    table('llrrrrr', r'Retained & Gamma range & $N$ & CS & Profit & TW & Cap binding (\%)',
          ([f'{100 * r.retained_mass:.0f}\\%', support(r), r.households, *changes(r),
            number(100 * r.cap_binding_share)] for _, r in trimming.iterrows()),
          r'Gamma trimming. Outcomes are percentage changes relative to each common policy. Quintile cutoffs change with the retained mass. The cap binding column gives the unweighted share of fitted schedule entries at the cap.',
          'tab:app-robust-trimming')
    table('lrrrrr', r'Cap & $N$ & CS & Profit & TW & Cap binding (\%)',
          ([f'{100 * r.cap:.0f}\\%', r.households, *changes(r),
            number(100 * r.cap_binding_share)] for _, r in caps.iterrows()),
          'Discount cap sensitivity. Outcomes are percentage changes relative to each common policy.',
          'tab:app-robust-cap')
    table('llrrrr', r'Focal & Initial state & $N$ & CS & Profit & TW',
          ([r.focal.capitalize(), 'Inside' if r.history == 'j' else 'Outside',
            r.households, *changes(r)] for _, r in focal.iterrows()),
          'Focal-category results. Outcomes are percentage changes relative to the common policy. Dollar changes, mean discounts and binding-cap shares appear in the accompanying CSV.',
          'tab:app-robust-focal')
    lines.append(r'\FloatBarrier')
    (output / 'appendix_exhibits.tex').write_text('\n'.join(lines) + '\n')
