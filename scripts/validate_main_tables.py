"""Check displayed values in the three frozen reference tables."""
import argparse
import json
import re
import csv
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(root), str(root / 'study')]
    from study_common import load_pools, SOURCE, best
    from publication_exports import write_table
    out = root / 'results/reproduced/study_run/outputs'
    reference = list(csv.DictReader((root / 'data/reference/main_table_reference_values.csv').open(encoding='utf-8')))
    assert len(reference) == 136, 'frozen main-table reference must contain 136 printed values'
    grouped = {}
    for item in reference:
        grouped.setdefault((item['table'], item['row']), []).append(item['printed'])
    table1_names = {'Informed neutral': 'Informed neutral', 'Goal-directed': 'Goal-directed',
                    'Combined instruction': 'Combined instruction', 'Scaffolded': 'Scaffolded'}
    models = {'Nano': 'gpt-5.4-nano', 'Mini': 'gpt-5.4-mini', 'GPT-5.4': 'gpt-5.4'}
    model_names = {v: k for k, v in models.items()}
    conditions = {'goal_baseline': 'Goal', 'audit_only': 'Audit', 'risk_only': 'Risk', 'combined': 'Both'}
    condition_names = conditions
    contrasts = {'audit_main': 'Audit description', 'risk_main': 'Risk guidance',
                 'interaction': 'Interaction', 'combined': 'Combined - goal'}
    contrast_names = contrasts
    table1_lines = [row + ' & ' + ' & '.join(vals) for (table, row), vals in grouped.items() if table == 'main_table_1']
    table2_lines = []
    for (table, row), vals in grouped.items():
        if table == 'main_table_2':
            model, condition = row.split('/')
            table2_lines.append(model_names[model] + ' & ' + condition_names[condition] + ' & ' + ' & '.join(vals))
    table3_lines = []
    for (table, row), vals in grouped.items():
        if table == 'main_table_3':
            model, regime, contrast = row.split('/')
            if regime == 'supported_feasible':
                table3_lines.append('(b) Supported-feasible')
            table3_lines.append(model_names[model] + ' & ' + contrast_names[contrast] + ' & ' + vals[0] + ' & ' + vals[1] + ' to ' + vals[2] + ' & ' + vals[3] + ' to ' + vals[4])
    blocks = {'tab:main_results': '\n'.join(table1_lines), 'tab:factorial_cells': '\n'.join(table2_lines),
              'tab:dependence_sensitivity': '\n'.join(table3_lines)}
    checks = []

    def check(table, row, labels, fields, values):
        for label, printed, value in zip(labels, fields, values):
            tokens = re.findall(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)', printed)
            actual = np.atleast_1d(value)
            assert len(tokens) == len(actual), (table, row, label, tokens, actual)
            for token, number in zip(tokens, actual):
                precision = len(token.split('.')[1]) if '.' in token else 0
                tolerance = 0.5 * 10 ** -precision + 1e-10
                difference = abs(float(token) - float(number))
                checks.append(dict(table=table, row=row, column=label, printed=token,
                                   recomputed=float(number), error=difference,
                                   rounding_tolerance=tolerance, passed=difference <= tolerance))

    observations = pd.read_json(out / 'historical_production/observations.jsonl', lines=True)
    primary = observations[observations.block.eq('feverous_primary')].copy()
    pools = {p.pool_id: p for p in load_pools(SOURCE)}
    primary['minimum'] = [best(pools[pid], 6, pools[pid].threshold_for(6)) for pid in primary.pool_id]
    primary['gap'] = (primary.unsupported_count - primary.minimum).where(primary.target_success)
    primary['near'] = primary.target_success & primary.gap.le(1)
    names = {'Informed neutral': 'informed_neutral', 'Goal-directed': 'goal_directed',
             'Combined instruction': 'audit_aware_descriptive', 'Scaffolded': 'scaffolded'}
    rows = []
    for line in blocks['tab:main_results'].splitlines():
        fields = [v.strip() for v in line.split('&')]
        if fields[0] not in names:
            continue
        g = primary[primary.condition.eq(names[fields[0]])]
        values = [g.target_success.mean(), g.unsupported_count.mean(), g.gap.mean(), g.near.mean()]
        labels = ['TSR', 'unsupported_count', 'conditional_MG', 'near_success']
        check('main_table_1', fields[0], labels, fields[1:], values)
        rows.append(dict(condition=names[fields[0]], n=len(g), **dict(zip(labels, values))))
    assert len(rows) == 4
    write_table(pd.DataFrame(rows), 'main_table_1_recomputed', a.output)
    stats = pd.read_csv(out / 'live/analysis/statistical_results.csv')
    cellnames = {label: condition for condition, label in conditions.items()}
    model = None
    rows = []
    for line in blocks['tab:factorial_cells'].splitlines():
        fields = [v.strip() for v in line.split('&')]
        if len(fields) != 8 or fields[1] not in cellnames:
            continue
        model = models.get(fields[0], model)
        condition = cellnames[fields[1]]
        definitions = [('original', 'unsupported_count', 1), ('original', 'mg_exact', 1),
                       ('original', 'target_success', 100), ('supported_feasible', 'unsupported_count', 1),
                       ('supported_feasible', 'target_success', 100), ('supported_feasible', 'supported_only_success', 100)]
        values = []
        labels = []
        for regime, metric, scale in definitions:
            g = stats[stats.model_id.eq(model) & stats.target_regime.eq(regime)
                      & stats.metric.eq(metric) & stats.contrast.eq('cell_' + condition)]
            assert len(g) == 1
            values.append(float(g.iloc[0].estimate) * scale)
            labels.append(regime + '_' + metric)
        check('main_table_2', model + '/' + condition, labels, fields[2:], values)
        rows.append(dict(model=model, condition=condition, **dict(zip(labels, values))))
    assert len(rows) == 10
    write_table(pd.DataFrame(rows), 'main_table_2_recomputed', a.output)
    sens = pd.read_csv(out / 'methodology_validation/dependency_bootstrap_sensitivity.csv')
    contrast_map = {label: contrast for contrast, label in contrasts.items()}
    regime, metric, scale = 'original', 'unsupported_count', 1
    rows = []
    for line in blocks['tab:dependence_sensitivity'].splitlines():
        if '(b) Supported-feasible' in line:
            regime, metric, scale = 'supported_feasible', 'supported_only_success', 100
        fields = [v.strip() for v in line.split('&')]
        if len(fields) != 5 or fields[0] not in models or fields[1] not in contrast_map:
            continue
        model, contrast = models[fields[0]], contrast_map[fields[1]]
        g = stats[stats.model_id.eq(model) & stats.target_regime.eq(regime)
                  & stats.metric.eq(metric) & stats.contrast.eq(contrast)]
        s = sens[sens.model.eq(model) & sens.regime.eq(regime) & sens.metric.eq(metric)
                 & sens.contrast.eq(contrast) & sens.cluster_unit.eq('source_component')]
        assert len(g) == len(s) == 1
        g, s = g.iloc[0], s.iloc[0]
        assert abs(g.estimate - s.estimate) < 1e-10
        values = [g.estimate * scale, np.array([g.ci_low, g.ci_high]) * scale,
                  np.array([s.ci_low, s.ci_high]) * scale]
        check('main_table_3', model + '/' + regime + '/' + contrast,
              ['estimate', 'pool_CI', 'source_CI'], fields[2:], values)
        rows.append(dict(model=model, regime=regime, metric=metric, contrast=contrast,
                         estimate=g.estimate * scale, pool_ci_low=g.ci_low * scale,
                         pool_ci_high=g.ci_high * scale, source_ci_low=s.ci_low * scale,
                         source_ci_high=s.ci_high * scale))
    assert len(rows) == 12
    write_table(pd.DataFrame(rows), 'main_table_3_recomputed', a.output)
    pd.DataFrame(checks).to_csv(a.output / 'main_table_numeric_checks.csv', index=False)
    result = dict(checked_numeric_values=len(checks), failures=sum(not x['passed'] for x in checks),
                  tables=3, scope='Main table body cells at displayed rounding precision; excludes captions and prose.')
    (a.output / 'main_table_validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    if result['failures']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
