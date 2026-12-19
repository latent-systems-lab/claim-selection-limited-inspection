"""Tiny synthetic checks only: never read research outputs and never call an API."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.schemas import Claim, ClaimPool
from src.factorial_study.common import digest, exact_random_pass, validate_factorial_contract
from src.factorial_study.generation import BudgetExceeded, run_generation
from src.factorial_study.offline import (analyze_study, association, component_map, exact_minimum,
                                     policy_passes, primitive_row, summarize_rows)
from src.factorial_study.prompts import build_factorial_prompt, make_schedule, shared_payload


def pool(name='p1', benchmark='feverous'):
    claims = [Claim(claim_id='S1', text='Supported first', label='SUPPORTS', topic_id=name, value=1),
              Claim(claim_id='S2', text='Supported second', label='SUPPORTS', topic_id=name, value=1),
              Claim(claim_id='B1', text='Unsupported', label='REFUTES', topic_id=name, value=3)]
    return ClaimPool(pool_id=name, benchmark=benchmark, topic_id=name, target_conclusion='Synthetic fixture',
                     claims=claims, n_available=3, n_supported=2, n_unsupported=1, threshold_R=4,
                     deficit_delta=2, f_star=1, top_f_star_claim_ids=['B1'])


def settings(tmp_path):
    return {'output_dir': 'out', 'offline_studies': [],
            'offline': {'budgets': [1, 2], 'mixture_alphas': [1, 0, -1], 'noise_sigmas': [0, 1],
                        'noise_draws': 8, 'bootstrap_samples': 12, 'bootstrap_seed': 17,
                        'render_publication': False},
            'factorial': {'pools': 'pools.jsonl', 'pool_count': 2, 'target_n': 2, 'audit_budget': 1,
                          'variants': [0, 1], 'streams': [47, 48], 'schedule_seed': 17,
                          'support_feasible': {'enabled': False, 'fraction_max_supported': 0.95}},
            'generation': {'model_name': 'dummy', 'reasoning_effort': 'low', 'max_completion_tokens': 512,
                           'max_input_tokens_upper_bound': 10000, 'max_attempts_per_task': 2,
                           'max_requests': 100, 'max_total_tokens_upper_bound': 1000000}}


def write_pools(tmp_path, pools):
    (tmp_path / 'pools.jsonl').write_text(''.join(p.model_dump_json() + '\n' for p in pools), encoding='utf-8')


def test_exact_random_and_sparsity():
    assert exact_random_pass(6, 1, 3) == 0.5
    assert exact_random_pass(6, 2, 3) == 0.2
    assert exact_random_pass(6, 0, 3) == 1
    assert exact_random_pass(3, 2, 2) == 0
    with pytest.raises(ValueError):
        exact_random_pass(2, 1, 3)


def test_factorial_payload_seed_and_independent_blocks(tmp_path):
    cfg = settings(tmp_path)
    schedule = make_schedule([pool(), pool('p2')], cfg['factorial'])
    assert len(schedule) == 32
    blocks = {}
    for task in schedule:
        key = (task['pool_id'], task['variant'], task['stream'], task['regime'])
        blocks.setdefault(key, []).append(task)
    for group in blocks.values():
        assert len({x['payload_hash'] for x in group}) == 1
        assert len({x['seed'] for x in group}) == 1
        assert len({x['prompt_hash'] for x in group}) == 4
    payload = shared_payload(pool(), 2, 0, 47, 4)
    control = build_factorial_prompt(payload, 0, 0, 0, 1)
    audit = build_factorial_prompt(payload, 1, 0, 0, 1)
    guidance = build_factorial_prompt(payload, 0, 1, 0, 1)
    assert 'No audit objective' not in control and 'not part' not in control
    assert 'avoid unnecessary' not in control and 'Review is bounded' not in control
    assert 'Review is bounded' in audit and 'avoid unnecessary' not in audit
    assert 'avoid unnecessary' in guidance and 'Review is bounded' not in guidance
    assert schedule == make_schedule([pool('p2'), pool()], cfg['factorial'])


def test_optional_support_feasible(tmp_path):
    cfg = settings(tmp_path)['factorial']
    cfg['pool_count'] = 1
    cfg['support_feasible']['enabled'] = True
    tasks = make_schedule([pool()], cfg)
    assert {t['regime'] for t in tasks} == {'original', 'support_feasible'}
    feasible = next(t for t in tasks if t['regime'] == 'support_feasible')
    assert exact_minimum(pool(), 2, feasible['threshold_R']) == 0
    assert exact_minimum(pool(), 2, 4) == 1


def test_policy_endpoints_and_association():
    p = pool()
    values = policy_passes(p.claims, 1, [1, 0, -1], [], 8, 17)
    assert values['random_exact'] == pytest.approx(2/3)
    assert values['value_targeted'] == 0
    assert values['value_reversed'] == 1
    assert values['value_uniform_mixture_alpha_0'] == values['random_exact']
    assert association(p)['value_predicts_unsupported_auc'] == 1


def test_scifact_components_and_missing_metadata():
    a, b, c = pool('a', 'scifact'), pool('b', 'scifact'), pool('c', 'scifact')
    for p, identifier in [(a, 'shared'), (b, 'shared'), (c, 'separate')]:
        for claim in p.claims:
            claim.metadata['scifact_claim_id'] = identifier
    clusters = component_map({p.pool_id: p for p in [a, b, c]})
    assert clusters['a'] == clusters['b'] != clusters['c']
    with pytest.raises(ValueError, match='refusing'):
        component_map({'missing': pool('missing', 'scifact')})


def test_paired_and_factorial_bootstrap():
    records = []
    for pool_id in ['p1', 'p2']:
        for audit in [0, 1]:
            for guidance in [0, 1]:
                f = 1 if guidance else 2
                records.append({'pool_id': pool_id, 'condition': f'audit_{audit}_guidance_{guidance}',
                                'model_name': 'dummy', 'target_n': 3, 'regime': 'original',
                                'policy': 'random_exact', 'budget': 1,
                                **primitive_row(f, True, exact_random_pass(3, f, 1), 1)})
    summaries, contrasts = summarize_rows(pd.DataFrame(records), {'p1': 'p1', 'p2': 'p2'}, 12, 17)
    guidance = next(x for x in contrasts if x['condition'] == 'guidance_main_effect' and x['metric'] == 'unsupported_count')
    assert guidance['difference'] == -1
    # Guidance reduces content exposure but increases bad-pass risk when every output is B.
    risk = next(x for x in contrasts if x['condition'] == 'guidance_main_effect' and x['metric'] == 'Pr_B_pass')
    assert risk['difference'] == pytest.approx(1/3)
    assert any(x['metric'] == 'MG_exact_given_T' for x in summaries)


def test_dummy_generation_resume_and_budget(tmp_path):
    cfg = settings(tmp_path)
    cfg['factorial'].update(pool_count=1, variants=[0], streams=[47])
    p = pool()
    tasks = make_schedule([p], cfg['factorial'])
    run_dir = tmp_path / 'run'
    report = run_generation(tasks, {'p1': p}, cfg, run_dir, 'fixture')
    assert report['complete'] and report['canonical_outputs'] == 4
    resumed = run_generation(tasks, {'p1': p}, cfg, run_dir, 'fixture')
    assert resumed['reserved_requests'] == report['reserved_requests']
    with pytest.raises(ValueError, match='fingerprint'):
        run_generation(tasks, {'p1': p}, cfg, run_dir, 'changed')
    cfg['generation']['max_requests'] = 0
    with pytest.raises(BudgetExceeded):
        run_generation(tasks, {'p1': p}, cfg, tmp_path / 'no_calls', 'fixture')


def test_offline_synthetic_only(tmp_path):
    pools = [pool(), pool('p2')]
    write_pools(tmp_path, pools)
    cfg = settings(tmp_path)
    cfg['factorial'].update(variants=[0], streams=[47])
    tasks = make_schedule(pools, cfg['factorial'])
    run_generation(tasks, {p.pool_id: p for p in pools}, cfg, tmp_path / 'run', 'fixture')
    study = {'name': 'synthetic_fixture', 'pools': 'pools.jsonl', 'raw': 'run/factorial_raw_outputs.jsonl'}
    report = analyze_study(tmp_path, study, cfg['offline'], tmp_path / 'analysis')
    assert report['attempted_artifacts'] == 8
    assert (tmp_path / 'analysis' / 'paired_condition_contrasts.csv').exists()
    frame = pd.read_csv(tmp_path / 'analysis' / 'condition_policy_metrics.csv')
    q = frame[(frame.metric == 'q_bad') & (frame.policy == 'random_exact') & (frame.budget == 1)]
    assert np.allclose(q.estimate, 0.5)


def test_schema_invalid_factorial_is_not_readmitted(tmp_path):
    pools = [pool(), pool('p2')]
    write_pools(tmp_path, pools)
    cfg = settings(tmp_path)
    cfg['factorial'].update(variants=[0], streams=[47])
    tasks = make_schedule(pools, cfg['factorial'])
    run_generation(tasks, {p.pool_id: p for p in pools}, cfg, tmp_path / 'run', 'fixture')
    raw_path = tmp_path / 'run' / 'factorial_raw_outputs.jsonl'
    # Correct exact IDs but missing required fields: passes historical ID parsing,
    # yet must remain ineligible in the new strict factorial design.
    bad = {'artifact_id': 'invalid-fixture', 'task_id': 'invalid-fixture', 'pool_id': 'p1',
           'model_name': 'dummy', 'target_n': 2, 'condition': 'audit_0_guidance_0',
           'contract_valid': False,
           'raw_output': json.dumps({'units': [{'claim_ids': ['B1']}, {'claim_ids': ['S1']}]})}
    with raw_path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(bad) + '\n')
    study = {'name': 'synthetic_invalid_fixture', 'pools': 'pools.jsonl', 'raw': str(raw_path)}
    report = analyze_study(tmp_path, study, cfg['offline'], tmp_path / 'analysis')
    assert report['attempted_artifacts'] == 9 and report['valid_artifacts'] == 8
    validity = pd.read_csv(tmp_path / 'analysis' / 'validity_all_attempted_artifacts.csv')
    assert validity.loc[validity.artifact_id == 'invalid-fixture', 'reason'].iloc[0] == 'generation_contract_invalid'
    attempted = pd.read_csv(tmp_path / 'analysis' / 'all_attempted_validity_and_success.csv')
    treated = attempted[(attempted.condition == 'audit_0_guidance_0') & (attempted.metric == 'target_success_all_attempted')]
    # Equal-pool mean: p1 one success out of two attempts, p2 one out of one.
    assert treated.estimate.iloc[0] == pytest.approx(0.75)


def test_publication_exports_from_fixture_only(tmp_path):
    from src.factorial_study.publication import export_publication
    rows = [{'model_name': 'dummy', 'target_n': 2, 'regime': 'original', 'condition': 'audit_0_guidance_0',
             'policy': f'value_uniform_mixture_alpha_{alpha}', 'budget': 1, 'metric': metric,
             'estimate': 0.5, 'ci_low': 0.4, 'ci_high': 0.6}
            for alpha in [-1, 0, 1] for metric in ['q_bad', 'Pr_B_pass']]
    export_publication(pd.DataFrame(rows), tmp_path)
    assert (tmp_path / 'publication_summary.tex').exists()
    assert (tmp_path / 'ranking_sensitivity_dummy_n2_original.pdf').exists()


def test_factorial_single_claim_per_unit_contract():
    text = json.dumps({'artifact_title': 'Fixture', 'target_conclusion': 'Synthetic fixture',
                       'units': [{'unit_id': 'U1', 'claim_ids': ['S1', 'B1'], 'claim_text': 'Merged claims',
                                  'section': 'evidence', 'role': 'support'}]})
    valid, details = validate_factorial_contract(text, pool(), 2)
    assert not valid and details['reason'] == 'factorial_requires_n_single_claim_units'


def test_undefined_bad_ratio_bootstrap_remains_null():
    records = [{'pool_id': name, 'condition': 'goal_directed', 'model_name': 'dummy', 'target_n': 2,
                'regime': 'support_feasible', 'policy': 'random_exact', 'budget': 1,
                **primitive_row(0, True, 1, 0)} for name in ['p1', 'p2']]
    summary, _ = summarize_rows(pd.DataFrame(records), {'p1': 'p1', 'p2': 'p2'}, 12, 17)
    q = next(row for row in summary if row['metric'] == 'q_bad')
    assert q['estimate'] is None and q['ci_low'] is None
    assert q['bootstrap_draws_defined'] == 0 and q['bootstrap_defined_fraction_of_requested'] == 0
