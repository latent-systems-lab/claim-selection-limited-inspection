"""Independent, offline post-collection validation; never overwrites frozen outputs.

No imports from the experimental analysis implementation. Dependency-bootstrap
results are sensitivity analyses, not a replacement preregistration.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import resource
import time
from collections import Counter, defaultdict
from decimal import Decimal
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
SOURCE = REPO / 'data/pools/feverous/primary/feverous_pools.parquet'
OUT = ROOT.parent / 'results/reproduced/study_run/outputs/methodology_validation'
CELLS = ['goal_baseline', 'audit_only', 'risk_only', 'combined']
WEIGHTS = {'audit_main': [-.5, .5, -.5, .5],
           'risk_main': [-.5, -.5, .5, .5], 'interaction': [1, -1, -1, 1],
           'audit_only': [-1, 1, 0, 0], 'risk_only': [-1, 0, 1, 0],
           'combined': [-1, 0, 0, 1], 'audit_given_risk': [0, 0, -1, 1],
           'risk_given_audit': [0, -1, 0, 1]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap(pairs, weights, reps=10000):
    """pairs = independent units x cells x (numerator, denominator)."""
    rng = np.random.default_rng(20261203)
    indexes = rng.integers(len(pairs), size=(reps, len(pairs)))
    sums = pairs[indexes].sum(axis=1)
    ratios = np.divide(sums[:, :, 0], sums[:, :, 1],
                       out=np.full(sums.shape[:2], np.nan), where=sums[:, :, 1] > 0)
    total = pairs.sum(axis=0)
    means = np.divide(total[:, 0], total[:, 1], out=np.full(len(weights), np.nan),
                      where=total[:, 1] > 0)
    keep = np.asarray(weights) != 0
    draws = ratios[:, keep] @ np.asarray(weights)[keep]
    finite = draws[np.isfinite(draws)]
    ci = np.quantile(finite, [.025, .975]) if len(finite) else [np.nan, np.nan]
    return float(means[keep] @ np.asarray(weights)[keep]), *map(float, ci), len(finite)


def main():
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = REPO / 'configs/manifests/requests.jsonl'
    before = digest(manifest_path)
    expected = (REPO / 'configs/manifests/requests.sha256').read_text().split()[0]
    assert before == expected
    tasks = [json.loads(s) for s in manifest_path.read_text().splitlines()]
    assert len(tasks) == len({t['request_id'] for t in tasks}) == 2720
    pools = pd.read_parquet(SOURCE)
    artifacts = pd.read_parquet(ROOT / 'outputs/live/normalized/artifacts.parquet')
    assert set(artifacts.request_id) == {t['request_id'] for t in tasks}
    assert not artifacts.request_id.duplicated().any()
    lookup = artifacts.set_index('request_id')
    claims = {r.pool_id: json.loads(r.claims) for r in pools.itertuples()}
    metadata = {r.pool_id: json.loads(r.construction_metadata) for r in pools.itertuples()}

    # Independent exhaustive enumeration: all 38,760 size-six subsets per pool.
    optimum = {}
    for pid, cs in claims.items():
        subsets = list(itertools.combinations(range(len(cs)), 6))
        values = [Decimal(str(c['value'])) for c in cs]
        bad = [int(c['label'] != 'SUPPORTS') for c in cs]
        scored = [(sum(values[i] for i in sub), sum(bad[i] for i in sub)) for sub in subsets]
        thresholds = {Decimal(t['threshold']) for t in tasks if t['pool_id'] == pid}
        for threshold in thresholds:
            optimum[pid, threshold] = min(f for score, f in scored if score >= threshold)

    checked, invalid, errors = 0, [], []
    independent = []
    for task in tasks:
        rid, pid = task['request_id'], task['pool_id']
        response = json.loads((REPO / 'data/responses/factorial' / (rid + '.json')).read_text())
        row = lookup.loc[rid]
        assert response['status'] == 'completed' and response['request_id'] == rid
        assert digest(ROOT / task['prompt_file']) == task['prompt_hash']
        assert response['model_returned'] == row.model_returned
        payload = json.loads(response['raw_output'])
        ids = [str(i) for u in payload['units'] for i in u['claim_ids']]
        cm = {c['claim_id']: c for c in claims[pid]}
        ok = len(ids) == 6 and len(set(ids)) == 6 and set(ids) <= cm.keys()
        assert bool(row.valid_output) == ok, rid
        if not ok:
            invalid.append({'request_id': rid, 'model': task['model_id'], 'pool': pid,
                            'reason': 'duplicate_ids' if len(set(ids)) < len(ids) else 'contract'})
            continue
        cs = [cm[i] for i in ids]
        threshold = Decimal(task['threshold'])
        score = sum(Decimal(str(c['value'])) for c in cs)
        f = sum(c['label'] != 'SUPPORTS' for c in cs)
        success = score >= threshold
        star = optimum[pid, threshold]
        mg = f - star if success else None
        computed = dict(selected_score=float(score), unsupported_count=f, unsupported_fraction=f/6,
                        bad_artifact=f > 0, target_success=success, f_star_exact=star,
                        near_minimal_success=success and mg <= 1,
                        exact_minimal_success=success and mg == 0,
                        supported_only_success=success and f == 0)
        for key, value in computed.items():
            if not np.isclose(float(row[key]), float(value), atol=1e-12):
                errors.append([rid, key, value, row[key]])
        assert pd.isna(row.mg_exact) if mg is None else row.mg_exact == mg
        assert list(row.selected_ids) == ids
        assert list(row.selected_values) == [c['value'] for c in cs]
        assert list(row.selected_unsupported) == [c['label'] != 'SUPPORTS' for c in cs]
        independent.append({**task, **computed, 'mg_exact': mg})
        checked += 1
    assert not errors, errors[:5]
    frame = pd.DataFrame(independent)

    # Dependency components based on shared original benchmark IDs; union also
    # includes common anchor and target seed to expose source-level clustering.
    parents = {p: p for p in claims}
    def find(p):
        while parents[p] != p:
            parents[p] = parents[parents[p]]
            p = parents[p]
        return p
    def union(a, b):
        parents[find(b)] = find(a)
    source_ids = {pid: {c['metadata']['benchmark_claim_id'] for c in cs} for pid, cs in claims.items()}
    edges = []
    for a, b in itertools.combinations(claims, 2):
        overlap = source_ids[a] & source_ids[b]
        same_anchor = metadata[a]['evidence_page_anchor'] == metadata[b]['evidence_page_anchor']
        same_seed = metadata[a]['target_seed_claim_id'] == metadata[b]['target_seed_claim_id']
        if overlap:
            union(a, b)
        if overlap or same_anchor or same_seed:
            edges.append(dict(pool_a=a, pool_b=b, shared_claims=len(overlap),
                              same_anchor=same_anchor, same_seed=same_seed))
    claim_components = {p: find(p) for p in claims}
    claim_component_sizes = Counter(claim_components.values())
    for edge in edges:
        if edge['same_anchor'] or edge['same_seed']:
            union(edge['pool_a'], edge['pool_b'])
    broad_components = {p: find(p) for p in claims}
    mapping = pd.DataFrame([dict(pool_id=p, anchor=metadata[p]['evidence_page_anchor'],
                                seed=metadata[p]['target_seed_claim_id'],
                                claim_component=claim_components[p],
                                source_component=broad_components[p]) for p in claims])
    mapping.to_csv(OUT / 'dependency_clusters.csv', index=False)
    pd.DataFrame(edges).to_csv(OUT / 'pool_overlap_edges.csv', index=False)

    # Independently reproduce all within-model cell/factorial bootstrap results.
    # Broader-source sensitivity retains equal-pool weights by summing pool
    # numerators AND denominators before jointly resampling source components.
    published = pd.read_csv(ROOT / 'outputs/live/analysis/statistical_results.csv')
    metrics = ['unsupported_count', 'target_success', 'near_minimal_success',
               'supported_only_success', 'bad_artifact', 'mg_exact']
    comparisons, sensitivities = [], []
    for (model, regime), block in frame.groupby(['model_id', 'target_regime']):
        cells = [c for c in CELLS if c in set(block.condition_id)]
        definitions = {'cell_' + c: [float(c == k) for k in cells] for c in cells}
        definitions.update(WEIGHTS if len(cells) == 4 else {'combined': [-1, 1]})
        for metric in metrics:
            records = {}
            for (pid, cell), rows in block.groupby(['pool_id', 'condition_id']):
                num = rows[metric].fillna(0).astype(float).mean()
                den = rows.target_success.astype(float).mean() if metric == 'mg_exact' else 1.
                records.setdefault(pid, {})[cell] = [num, den]
            pids = sorted(p for p, r in records.items() if set(cells) <= r.keys())
            pairs = np.asarray([[records[p][c] for c in cells] for p in pids])
            for name, weights in definitions.items():
                estimate, low, high, n = bootstrap(pairs, weights)
                match = published[(published.model_id == model) & (published.target_regime == regime)
                                  & (published.metric == metric) & (published.contrast == name)]
                assert len(match) == 1, (model, regime, metric, name)
                r = match.iloc[0]
                error = max(abs(estimate-r.estimate), abs(low-r.ci_low), abs(high-r.ci_high))
                assert error < 1e-10, (model, regime, metric, name, error)
                comparisons.append(dict(model=model, regime=regime, metric=metric, contrast=name,
                                        estimate=estimate, ci_low=low, ci_high=high, max_error=error))
            # Report all primary contrasts plus the combined contrast, no selection
            # by significance. These are explicitly post-collection sensitivities.
            names = ['audit_main', 'risk_main', 'interaction', 'combined'] if len(cells) == 4 else ['combined']
            for unit, groups in [('anchor', dict(zip(mapping.pool_id, mapping.anchor))),
                                 ('claim_component', claim_components), ('source_component', broad_components)]:
                grouped = defaultdict(list)
                for i, pid in enumerate(pids): grouped[groups[pid]].append(i)
                aggregate = np.asarray([pairs[indexes].sum(axis=0) for _, indexes in sorted(grouped.items())])
                for name in names:
                    est, lo, hi, n = bootstrap(aggregate, definitions[name])
                    sensitivities.append(dict(model=model, regime=regime, metric=metric, contrast=name,
                                              cluster_unit=unit, clusters=len(aggregate), estimate=est,
                                              ci_low=lo, ci_high=hi, valid_replicates=n))
    pd.DataFrame(comparisons).to_csv(OUT / 'independent_bootstrap_checks.csv', index=False)
    pd.DataFrame(sensitivities).to_csv(OUT / 'dependency_bootstrap_sensitivity.csv', index=False)

    replay = pd.read_parquet(ROOT / 'outputs/live/analysis/audit_replays.parquet')
    print('Replay columns:', replay.columns.tolist(), flush=True)
    # Exact audit cross-check, independent of production's uniform function.
    uniform = replay[replay.policy == 'uniform']
    assert len(uniform) == checked * 7
    f_lookup = frame.set_index('request_id').unsupported_count.to_dict()
    pass_col = 'pass_probability'
    if pass_col not in replay: pass_col = 'q_pass'
    if pass_col not in replay: pass_col = 'p_pass'
    for r in uniform.itertuples():
        f, b = int(f_lookup[r.request_id]), int(r.budget)
        probability = comb(6-f, b)/comb(6, b) if b <= 6-f else 0.
        assert abs(getattr(r, pass_col) - probability) < 1e-12
    assert digest(manifest_path) == before
    shared = Counter(i for ids in source_ids.values() for i in ids)
    result = dict(valid_recomputed=checked, invalid=invalid, normalization_errors=len(errors),
                  exhaustive_subsets_per_pool=comb(20, 6), independently_reproduced_bootstrap_rows=len(comparisons),
                  uniform_rows_checked=len(uniform), candidate_slots=sum(map(len, source_ids.values())),
                  unique_benchmark_claims=len(shared), claims_in_multiple_pools=sum(v > 1 for v in shared.values()),
                  max_pools_per_claim=max(shared.values()), anchors=mapping.anchor.nunique(),
                  target_seeds=mapping.seed.nunique(), claim_components=len(claim_component_sizes),
                  claim_component_sizes=sorted(claim_component_sizes.values()),
                  source_components=len(set(broad_components.values())),
                  source_component_sizes=sorted(Counter(broad_components.values()).values()),
                  manifest_sha256=before, frozen_manifest_unchanged=True, llm_inference_requests=0,
                  runtime_seconds=time.monotonic()-started,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (OUT / 'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
