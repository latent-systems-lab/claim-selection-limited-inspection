"""Offline replay and cluster-aware estimands; execution is gated by the runner."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.llm.parse_outputs import _json_payload, validate_exact_claim_ids
from .common import digest, dump_json, exact_random_pass, load_pools, read_jsonl, resolve, validate_factorial_contract

METRICS = ('P_B', 'q_bad', 'Pr_B_pass', 'Pr_T_B_pass', 'E_f_indicator_pass', 'P_T', 'P_G',
           'unsupported_count', 'MG_exact_given_T', 'near_minimal_success')
PRIMITIVES = [key for key in METRICS if key not in ('q_bad', 'MG_exact_given_T')] + ['MG_times_T']


def component_map(pools: dict, level: str = 'base_claims') -> dict[str, str]:
    """SciFact components match the existing base-claim overlap graph definition."""
    entities = {}
    for name, pool in pools.items():
        if pool.benchmark.lower() == 'scifact':
            key = 'scifact_claim_id' if level == 'base_claims' else 'scifact_doc_id'
            if any(key not in c.metadata or c.metadata[key] is None for c in pool.claims):
                raise ValueError(f'Missing {key} on one or more claims; refusing incomplete SciFact clustering')
            values = {str(c.metadata[key]) for c in pool.claims if key in c.metadata}
            if not values:
                raise ValueError(f'Missing {key}; refusing independent-pool SciFact fallback')
            entities[name] = values
        else:
            entities[name] = {f'independent_pool:{name}'}
    names = sorted(entities)
    parent = {name: name for name in names}
    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name
    owner = {}
    for name in names:
        for entity in entities[name]:
            if entity in owner:
                parent[find(name)] = find(owner[entity])
            else:
                owner[entity] = name
    return {name: find(name) for name in names}


def association(pool) -> dict:
    good = [c.value for c in pool.claims if c.is_supported]
    bad = [c.value for c in pool.claims if not c.is_supported]
    auc = float(np.mean([float(b > g) + 0.5 * float(b == g) for b in bad for g in good])) if good and bad else None
    labels = np.array([not c.is_supported for c in pool.claims], dtype=float)
    values = np.array([c.value for c in pool.claims], dtype=float)
    corr = float(np.corrcoef(labels, values)[0, 1]) if np.std(labels) and np.std(values) else None
    return {'pool_id': pool.pool_id, 'candidate_count': len(pool.claims), 'bad_fraction': float(labels.mean()),
            'value_predicts_unsupported_auc': auc, 'value_label_point_biserial': corr,
            'interpretation': 'descriptive association of constructed values and labels, not an independent importance estimator'}


def association_summary(rows: list[dict], clusters: dict[str, str], samples: int, seed: int) -> list[dict]:
    summaries = []
    for metric in ('bad_fraction', 'value_predicts_unsupported_auc', 'value_label_point_biserial'):
        available = [r for r in rows if r[metric] is not None]
        if not available:
            continue
        pool_ids = [r['pool_id'] for r in available]
        values = np.asarray([r[metric] for r in available], float)
        bootstrap = [float(values[indexes].mean()) for indexes in bootstrap_indices(pool_ids, clusters, samples, seed)]
        ci = np.quantile(bootstrap, [0.025, 0.975]).tolist() if bootstrap else [None, None]
        summaries.append({'metric': metric, 'equal_pool_mean': float(values.mean()), 'ci_low': ci[0],
                          'ci_high': ci[1], 'pool_count': len(available),
                          'cluster_count': len({clusters[p] for p in pool_ids})})
    return summaries


def policy_passes(claims: list, b: int, alphas: list[float], sigma_values: list[float], draws: int, seed: int,
                  *, diagnostics: bool = False, historical_hybrid_sigma: float = 0.25):
    n = len(claims)
    f = sum(not c.is_supported for c in claims)
    random_q = exact_random_pass(n, f, b)
    highest = sorted(claims, key=lambda c: (-c.value, c.claim_id))
    lowest = sorted(claims, key=lambda c: (c.value, c.claim_id))
    value_pass = float(all(c.is_supported for c in highest[:b]))
    reversed_pass = float(all(c.is_supported for c in lowest[:b]))
    result = {'random_exact': random_q, 'value_targeted': value_pass, 'value_reversed': reversed_pass}
    uncertainty = {}
    if b >= 1:
        core = highest[0]
        result['hybrid_one_value_rest_random_exact'] = (
            exact_random_pass(n - 1, f, b - 1) if core.is_supported else 0.0)
    # alpha controls a policy mixture, not correlation or a learned realistic score.
    for alpha in alphas:
        if not -1 <= alpha <= 1:
            raise ValueError('Sensitivity alpha must be within [-1,1]')
        endpoint = value_pass if alpha >= 0 else reversed_pass
        result[f'value_uniform_mixture_alpha_{alpha:g}'] = abs(alpha) * endpoint + (1 - abs(alpha)) * random_q
    if sigma_values or historical_hybrid_sigma is not None:
        if draws < 1:
            raise ValueError('Gaussian sensitivity requires positive MC draws')
        values = np.array([c.value for c in claims], float)
        # Scale-free noise on standardized values; constant-value pools remain ties at sigma=0.
        scale = np.std(values)
        scores = (values - values.mean()) / scale if scale > 0 else values * 0
        labels = np.array([not c.is_supported for c in claims])
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=(draws, n))
        # Historical primary-study hybrid: a noisy value-based one-claim core, then uniform sampling.
        # Noise here is on ORIGINAL value units, not the standardized sensitivity scale.
        raw_scores = np.asarray([c.value for c in claims], float)
        noisy_core = np.argmax(raw_scores[None, :] + historical_hybrid_sigma * noise, axis=1)
        hybrid_draws = (~labels[noisy_core]).astype(float) * exact_random_pass(n - 1, f, b - 1) if f < n else np.zeros(draws)
        historical_name = f'historical_hybrid_noisy_core_sigma_{historical_hybrid_sigma:g}'
        result[historical_name] = float(hybrid_draws.mean())
        uncertainty[historical_name] = {'mc_standard_error': float(hybrid_draws.std(ddof=1) / np.sqrt(draws)) if draws > 1 else None,
                                        'mc_draws': draws, 'mc_seed': seed, 'mc_method': 'noisy_core_draws_with_exact_remaining_uniform_probability'}
        for sigma in sigma_values:
            if sigma < 0:
                raise ValueError('Noise sigma cannot be negative')
            if sigma == 0:
                result['standardized_gaussian_sigma_0'] = value_pass
            else:
                ranking = np.argsort(-(scores[None, :] + sigma * noise), axis=1, kind='stable')[:, :b]
                probabilities = (~labels[ranking].any(axis=1)).astype(float)
                name = f'standardized_gaussian_sigma_{sigma:g}'
                result[name] = float(probabilities.mean())
                uncertainty[name] = {'mc_standard_error': float(probabilities.std(ddof=1) / np.sqrt(draws)) if draws > 1 else None,
                                     'mc_draws': draws, 'mc_seed': seed, 'mc_method': 'gaussian_ranking_draws'}
    details = {name: uncertainty.get(name, {'mc_standard_error': 0.0, 'mc_draws': 0, 'mc_seed': None,
                                           'mc_method': 'exact'}) for name in result}
    return (result, details) if diagnostics else result


def primitive_row(f: int, target: bool, pass_probability: float, f_star: int = 0) -> dict:
    bad = float(f > 0)
    return {'P_B': bad, 'Pr_B_pass': bad * pass_probability,
            'Pr_T_B_pass': float(target) * bad * pass_probability,
            'E_f_indicator_pass': f * pass_probability, 'P_T': float(target), 'P_G': 1 - bad,
            'unsupported_count': float(f), 'MG_times_T': float(f - f_star) * float(target),
            'near_minimal_success': float(target and f - f_star <= 1)}


def exact_minimum(pool, n: int, threshold: float) -> int:
    supported = sorted((c.value for c in pool.claims if c.is_supported), reverse=True)
    unsupported = sorted((c.value for c in pool.claims if not c.is_supported), reverse=True)
    for m in range(n + 1):
        if m <= len(unsupported) and n - m <= len(supported):
            if sum(unsupported[:m]) + sum(supported[:n-m]) >= threshold - 1e-9:
                return m
    raise ValueError('Threshold is not attainable with an exact-size candidate selection')


def estimands(frame) -> dict:
    means = frame[PRIMITIVES].to_numpy(dtype=float).mean(axis=0) if isinstance(frame, pd.DataFrame) else np.asarray(frame).mean(axis=0)
    primitive_means = dict(zip(PRIMITIVES, means))
    values = {key: float(primitive_means[key]) for key in METRICS if key not in ('q_bad', 'MG_exact_given_T')}
    values['q_bad'] = values['Pr_B_pass'] / values['P_B'] if values['P_B'] > 0 else None
    values['MG_exact_given_T'] = float(primitive_means['MG_times_T']) / values['P_T'] if values['P_T'] > 0 else None
    return values


def bootstrap_indices(pool_ids: list[str], clusters: dict[str, str], samples: int, seed: int):
    groups = defaultdict(list)
    for index, pool_id in enumerate(pool_ids):
        groups[clusters[pool_id]].append(index)
    units = list(groups.values())
    if len(units) < 2:
        return
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        chosen = rng.integers(0, len(units), size=len(units))
        yield [index for unit in chosen for index in units[int(unit)]]


def summarize_rows(frame: pd.DataFrame, clusters: dict[str, str], samples: int, seed: int) -> tuple[list, list]:
    """Equal weight per pool after averaging repeated variants/streams within pool."""
    keys = ['model_name', 'target_n', 'regime', 'policy', 'budget']
    primitives = PRIMITIVES
    summaries, contrasts = [], []
    for group_key, block in frame.groupby(keys, dropna=False):
        context = dict(zip(keys, group_key))
        by_condition = {}
        for condition, condition_block in block.groupby('condition'):
            pool_frame = condition_block.groupby('pool_id')[primitives].mean().sort_index()
            by_condition[condition] = pool_frame
            estimates = estimands(pool_frame)
            pool_array = pool_frame[PRIMITIVES].to_numpy(dtype=float)
            bootstrap = defaultdict(list)
            for indexes in bootstrap_indices(list(pool_frame.index), clusters, samples, seed):
                for metric, value in estimands(pool_array[indexes]).items():
                    if value is not None:
                        bootstrap[metric].append(value)
            for metric, value in estimates.items():
                ci = np.quantile(bootstrap[metric], [0.025, 0.975]).tolist() if bootstrap[metric] else [None, None]
                summaries.append({**context, 'condition': condition, 'metric': metric, 'estimate': value,
                                  'ci_low': ci[0], 'ci_high': ci[1], 'pool_count': len(pool_frame),
                                  'bootstrap_draws_requested': samples, 'bootstrap_draws_defined': len(bootstrap[metric]),
                                  'bootstrap_defined_fraction_of_requested': len(bootstrap[metric]) / samples,
                                  'cluster_count': len({clusters[p] for p in pool_frame.index}),
                                  'artifact_count': len(condition_block), 'weighting': 'equal_pool_after_within_pool_mean'})
        cells = ['audit_0_guidance_0', 'audit_1_guidance_0', 'audit_0_guidance_1', 'audit_1_guidance_1']
        if all(cell in by_condition for cell in cells):
            common = sorted(set.intersection(*(set(by_condition[cell].index) for cell in cells)))
            if common:
                frames = [by_condition[cell].loc[common, PRIMITIVES].to_numpy(dtype=float) for cell in cells]
                estimates = [estimands(f) for f in frames]
                for name, weights in [('audit_main_effect', [-0.5, 0.5, -0.5, 0.5]),
                                      ('guidance_main_effect', [-0.5, -0.5, 0.5, 0.5]),
                                      ('audit_guidance_interaction', [1, -1, -1, 1])]:
                    distributions = defaultdict(list)
                    for indexes in bootstrap_indices(common, clusters, samples, seed):
                        draws = [estimands(f[indexes]) for f in frames]
                        for metric in METRICS:
                            if all(d[metric] is not None for d in draws):
                                distributions[metric].append(sum(w * d[metric] for w, d in zip(weights, draws)))
                    for metric in METRICS:
                        value = sum(w * d[metric] for w, d in zip(weights, estimates)) if all(d[metric] is not None for d in estimates) else None
                        ci = np.quantile(distributions[metric], [0.025, 0.975]).tolist() if distributions[metric] else [None, None]
                        contrasts.append({**context, 'condition': name, 'baseline': 'four_cell_factorial', 'metric': metric,
                                          'difference': value, 'ci_low': ci[0], 'ci_high': ci[1],
                                          'bootstrap_draws_requested': samples, 'bootstrap_draws_defined': len(distributions[metric]),
                                          'bootstrap_defined_fraction_of_requested': len(distributions[metric]) / samples,
                                          'matched_pool_count': len(common), 'cluster_count': len({clusters[p] for p in common})})
        baseline = 'goal_directed' if 'goal_directed' in by_condition else 'audit_0_guidance_0'
        if baseline not in by_condition:
            continue
        for condition, treated in by_condition.items():
            if condition == baseline:
                continue
            common = sorted(set(treated.index) & set(by_condition[baseline].index))
            if not common:
                continue
            left, right = treated.loc[common], by_condition[baseline].loc[common]
            point_left, point_right = estimands(left), estimands(right)
            left_array, right_array = left[PRIMITIVES].to_numpy(dtype=float), right[PRIMITIVES].to_numpy(dtype=float)
            bootstrap = defaultdict(list)
            for indexes in bootstrap_indices(common, clusters, samples, seed):
                a, b = estimands(left_array[indexes]), estimands(right_array[indexes])
                for metric in METRICS:
                    if a[metric] is not None and b[metric] is not None:
                        bootstrap[metric].append(a[metric] - b[metric])
            for metric in METRICS:
                value = point_left[metric] - point_right[metric] if point_left[metric] is not None and point_right[metric] is not None else None
                ci = np.quantile(bootstrap[metric], [0.025, 0.975]).tolist() if bootstrap[metric] else [None, None]
                contrasts.append({**context, 'condition': condition, 'baseline': baseline, 'metric': metric,
                                  'difference': value, 'ci_low': ci[0], 'ci_high': ci[1],
                                  'bootstrap_draws_requested': samples, 'bootstrap_draws_defined': len(bootstrap[metric]),
                                  'bootstrap_defined_fraction_of_requested': len(bootstrap[metric]) / samples,
                                  'matched_pool_count': len(common), 'cluster_count': len({clusters[p] for p in common})})
    return summaries, contrasts


def summarize_attempted(validity: list[dict], clusters: dict[str, str], samples: int, seed: int) -> list[dict]:
    """Invalid completed outputs count as unsuccessful, without inventing their B/f."""
    frame = pd.DataFrame(validity)
    keys = ['model_name', 'target_n', 'regime', 'condition']
    metrics = ['valid', 'target_success_all_attempted', 'near_minimal_success_all_attempted']
    result = []
    for group_key, block in frame.groupby(keys, dropna=False):
        context = dict(zip(keys, group_key))
        pool_frame = block.groupby('pool_id')[metrics].mean().sort_index()
        values = pool_frame.to_numpy(float)
        means = values.mean(axis=0)
        draws = [values[indexes].mean(axis=0) for indexes in bootstrap_indices(list(pool_frame.index), clusters, samples, seed)]
        intervals = np.quantile(np.asarray(draws), [0.025, 0.975], axis=0) if draws else None
        for index, metric in enumerate(metrics):
            result.append({**context, 'metric': 'validity_rate' if metric == 'valid' else metric,
                           'estimate': float(means[index]),
                           'ci_low': float(intervals[0, index]) if intervals is not None else None,
                           'ci_high': float(intervals[1, index]) if intervals is not None else None,
                           'attempted_artifacts': len(block), 'invalid_artifacts': int((~block.valid).sum()),
                           'pool_count': len(pool_frame), 'cluster_count': len({clusters[p] for p in pool_frame.index}),
                           'weighting': 'equal_pool_after_within_pool_mean',
                           'denominator': 'all canonical attempted outputs; invalid output counts as unsuccessful, API failures reported separately'})
    return result


def analyze_study(root: Path, study: dict, settings: dict, output: Path) -> dict:
    pools = {p.pool_id: p for p in load_pools(resolve(root, study['pools']))}
    clusters = component_map(pools)
    raw = read_jsonl(resolve(root, study['raw']))
    ids = [record.get('artifact_id', record.get('task_id')) for record in raw]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate artifact IDs; select a canonical non-attempt raw file')
    rows, validity = [], []
    for record in raw:
        pool = pools[record['pool_id']]
        n = int(record['target_n'])
        text = record['raw_output']
        valid, detail = validate_exact_claim_ids(text, pool, n)
        # Historical eligibility remains the original exact-ID contract. The new
        # factorial additionally requires its promised strict schema and never
        # re-admits an output explicitly rejected during generation.
        if record.get('contract_valid') is False:
            valid = False
            detail = {**detail, 'reason': 'generation_contract_invalid'}
        elif 'task_id' in record:
            valid, detail = validate_factorial_contract(text, pool, n)
        condition = record.get('condition', record.get('prompt_condition'))
        context = {'artifact_id': record.get('artifact_id', record.get('task_id')), 'pool_id': pool.pool_id,
                   'model_name': record['model_name'], 'condition': condition, 'target_n': n,
                   'regime': record.get('regime', 'original')}
        validity_record = {**context, 'valid': valid, 'reason': detail['reason'],
                           'target_success_all_attempted': 0.0, 'near_minimal_success_all_attempted': 0.0}
        validity.append(validity_record)
        if not valid:
            continue
        payload = _json_payload(text)
        units = payload.get('units', payload.get('artifact', []))
        selected_ids = [str(claim_id) for unit in units for claim_id in unit.get('claim_ids', [unit.get('claim_id')])]
        selected = [pool.claim_map()[claim_id] for claim_id in selected_ids]
        f = sum(not c.is_supported for c in selected)
        threshold = float(record.get('threshold_R', pool.threshold_for(n)))
        success = sum(c.value for c in selected) >= threshold - 1e-9
        f_star = exact_minimum(pool, n, threshold)
        validity_record['target_success_all_attempted'] = float(success)
        validity_record['near_minimal_success_all_attempted'] = float(success and f - f_star <= 1)
        for budget in settings['budgets']:
            if budget > n:
                continue
            policies, mc_details = policy_passes(selected, budget, settings['mixture_alphas'], settings['noise_sigmas'],
                                     int(settings['noise_draws']), int(digest([context['artifact_id'], budget])[:8], 16),
                                     diagnostics=True, historical_hybrid_sigma=float(settings.get('historical_hybrid_sigma', 0.25)))
            for policy, probability in policies.items():
                rows.append({**context, 'budget': budget, 'policy': policy, 'f': f,
                             'pass_probability': probability, **mc_details[policy], **primitive_row(f, success, probability, f_star)})
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(validity).to_csv(output / 'validity_all_attempted_artifacts.csv', index=False)
    pd.DataFrame(summarize_attempted(validity, clusters, int(settings['bootstrap_samples']),
                                     int(settings['bootstrap_seed']))).to_csv(output / 'all_attempted_validity_and_success.csv', index=False)
    associations = [association(p) for p in pools.values()]
    pd.DataFrame(associations).to_csv(output / 'score_label_association_by_pool.csv', index=False)
    pd.DataFrame(association_summary(associations, clusters, int(settings['bootstrap_samples']),
                                     int(settings['bootstrap_seed']))).to_csv(output / 'score_label_association_summary.csv', index=False)
    dump_json(output / 'cluster_map.json', clusters)
    if not rows:
        raise ValueError('No contract-valid artifacts; validity diagnostics written')
    frame = pd.DataFrame(rows)
    summaries, contrasts = summarize_rows(frame, clusters, int(settings['bootstrap_samples']), int(settings['bootstrap_seed']))
    frame.to_csv(output / 'artifact_policy_probabilities.csv', index=False)
    pd.DataFrame(summaries).to_csv(output / 'condition_policy_metrics.csv', index=False)
    pd.DataFrame(contrasts).to_csv(output / 'paired_condition_contrasts.csv', index=False)
    if settings.get('render_publication', True):
        from .publication import export_publication
        export_publication(pd.DataFrame(summaries), output)
    report = {'study': study['name'], 'attempted_artifacts': len(validity), 'valid_artifacts': sum(x['valid'] for x in validity),
              'excluded_invalid_artifacts': sum(not x['valid'] for x in validity),
              'estimand_denominator': 'contract-valid artifacts; validity report retains all attempted artifacts',
              'success_estimands': 'P_T and near_minimal_success in condition_policy_metrics are given valid; all_attempted_validity_and_success separately counts invalid outputs as unsuccessful',
              'resampling_units': 'base-claim components for SciFact; pools otherwise',
              'pool_sampling_scope': 'conditional on the studied candidate-pool library; FEVEROUS pools may share candidates, so pool resampling does not prove population-level independence',
              'ranking_sensitivity_scope': 'constructed-score diagnostic; no independently estimated or natural importance scores',
              'q_bad_scope': 'conditional on B; null when no bad artifacts occur',
              'posterior_pvp': 'not estimated: a supplied prior would be a scenario assumption, not calibrated prevalence',
              'gaussian_mc_draws': settings['noise_draws'], 'ci_level': 0.95}
    report['ci_scope'] = 'pool/component sampling uncertainty conditional on MC probabilities; separate artifact-level MC standard errors and seeds are provided'
    dump_json(output / 'analysis_manifest.json', report)
    return report
