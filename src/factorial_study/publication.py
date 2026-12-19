"""Publication exports, invoked only after an approved analysis has produced data."""
from pathlib import Path

import pandas as pd


def latex_escape(value) -> str:
    value = str(value)
    return ''.join({'_': r'\_', '%': r'\%', '&': r'\&', '#': r'\#', '{': r'\{', '}': r'\}'}.get(c, c) for c in value)


def export_publication(summary: pd.DataFrame, output: Path) -> None:
    policies = ['random_exact', 'value_targeted', 'historical_hybrid_noisy_core_sigma_0.25',
                'hybrid_one_value_rest_random_exact']
    metrics = ['unsupported_count', 'MG_exact_given_T', 'P_T', 'P_B', 'q_bad', 'Pr_B_pass',
               'Pr_T_B_pass', 'E_f_indicator_pass']
    table = summary[summary.policy.isin(policies) & summary.metric.isin(metrics)].copy()
    table.to_csv(output / 'publication_summary.csv', index=False)
    columns = ['model_name', 'target_n', 'regime', 'condition', 'policy', 'budget', 'metric', 'estimate', 'ci_low', 'ci_high']
    lines = [r'\begin{longtable}{lllllrlrrr}', ' & '.join(latex_escape(c) for c in columns) + r' \\', r'\hline']
    for record in table[columns].to_dict('records'):
        cells = []
        for key in columns:
            value = record[key]
            if pd.isna(value):
                cells.append('--')
            elif key in ('estimate', 'ci_low', 'ci_high'):
                cells.append(f'{value:.4f}')
            else:
                cells.append(latex_escape(value))
        lines.append(' & '.join(cells) + r' \\')
    lines.append(r'\end{longtable}')
    (output / 'publication_summary.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    # The source CSV accompanies every curve; it contains only executed, verified analysis rows.
    curves = summary[summary.policy.str.startswith('value_uniform_mixture_alpha_') &
                     summary.metric.isin(['q_bad', 'Pr_B_pass'])].copy()
    curves['mixture_alpha'] = curves.policy.str.removeprefix('value_uniform_mixture_alpha_').astype(float)
    curves.to_csv(output / 'ranking_sensitivity_figure_source.csv', index=False)
    if curves.empty:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for (model, n, regime), block in curves.groupby(['model_name', 'target_n', 'regime']):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
        for ax, metric in zip(axes, ['q_bad', 'Pr_B_pass']):
            for (condition, budget), data in block[block.metric == metric].groupby(['condition', 'budget']):
                data = data.sort_values('mixture_alpha')
                ax.plot(data.mixture_alpha, data.estimate, marker='.', label=f'{condition}, b={budget}')
            ax.set_xlabel('Policy mixture: reversed (-1), uniform (0), value-based (+1)')
            ax.set_ylabel('Pr(pass | B)' if metric == 'q_bad' else 'Pr(B and pass)')
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.2)
        axes[1].legend(fontsize=6, loc='center left', bbox_to_anchor=(1.02, 0.5))
        fig.suptitle('Constructed-ranking sensitivity (not independent importance estimation)', fontsize=10)
        fig.tight_layout()
        safe_model = ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(model))
        path = output / f'ranking_sensitivity_{safe_model}_n{n}_{regime}'
        fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
        fig.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight')
        plt.close(fig)
