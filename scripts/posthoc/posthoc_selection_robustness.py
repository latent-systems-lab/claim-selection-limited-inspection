"""Post-hoc robustness on frozen FEVEROUS artifacts; offline, no provider clients.

Inputs and frozen
results are read-only. Exact enumeration marginalizes baseline tie breaking.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import resource
import socket
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

CELLS = ['goal_baseline', 'audit_only', 'risk_only', 'combined']
STRATEGIES = ['uniform_selection', 'uniform_feasible_selection',
              'greedy_highest_value', 'oracle_minimum_unsupported']
METRICS = ['unsupported_count', 'unsupported_fraction', 'target_success',
           'near_minimal_success', 'exact_minimal_success', 'supported_only_success',
           'bad_artifact', 'mg_exact', 'q_bad', 'joint_bad_pass', 'target_bad_pass',
           'pass_probability', 'target_pass', 'bad_given_pass',
           'bad_given_target_pass', 'expected_unsupported_pass']
CONTRASTS = {'audit_main': [-.5, .5, -.5, .5],
             'risk_main': [-.5, -.5, .5, .5],
             'interaction': [1, -1, -1, 1], 'combined': [-1, 0, 0, 1],
             'risk_minus_audit': [0, -1, 1, 0]}
SEED = 20261207
REPS = 10000


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()


def prohibit_network(*args, **kwargs):
    raise RuntimeError('Network is disabled in this offline analysis')


def divide(num, den):
    return np.divide(num, den, out=np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), np.nan), where=np.asarray(den)>0)


def outcome_pairs(f, success, optimum, n=6, budget=3):
    """Per artifact sufficient statistics; ratios never average conditional means."""
    f=np.asarray(f, dtype=float); t=np.asarray(success, dtype=float)
    bad=(f>0).astype(float)
    q=np.array([math.comb(n-int(x), budget)/math.comb(n, budget)
                if budget<=n-int(x) else 0. for x in f])
    gap=(f-optimum)*t
    assert (gap>=-1e-12).all()
    one=np.ones(len(f))
    values = [(f,one),(f/n,one),(t,one),
              (t*(f-optimum<=1),one),(t*(f==optimum),one),
              (t*(f==0),one),(bad,one),(gap,t),(bad*q,bad),
              (bad*q,one),(t*bad*q,one),(q,one),(t*q,one),
              (bad*q,q),(t*bad*q,t*q),(f*q,one)]
    result=np.stack([np.column_stack(v) for v in values],axis=1)
    assert np.allclose(q,1-bad+bad*q)
    assert np.allclose((bad*q),bad*q)
    return result


def enumerate_pool(claims, thresholds, n=6):
    """Integer-exact scores, including decimal threshold comparisons."""
    vals=[Decimal(str(c['value'])) for c in claims]
    limits={k:Decimal(str(v)) for k,v in thresholds.items()}
    places=max(0,*[-x.as_tuple().exponent for x in vals+list(limits.values())])
    scale=10**places
    integers=[int(x*scale) for x in vals]
    assert max(map(abs,integers))*n < np.iinfo(np.int64).max
    combos=np.array(list(itertools.combinations(range(len(claims)),n)),dtype=np.int16)
    scores=np.array(integers,dtype=np.int64)[combos].sum(axis=1)
    bad=np.array([c['label']!='SUPPORTS' for c in claims],dtype=np.int16)
    counts=bad[combos].sum(axis=1)
    assert len(combos)==math.comb(len(claims),n)
    assert abs(counts.mean()-n*bad.mean())<1e-12
    greedy=scores==scores.max()  # All maximum-score subsets: ties use values only.
    assert scores.max()==sum(sorted(integers,reverse=True)[:n])
    result={}
    for regime,threshold in limits.items():
        success=scores>=int(threshold*scale)
        assert success.any()
        optimum=int(counts[success].min())
        masks=[np.ones(len(scores),bool),success,greedy,success&(counts==optimum)]
        outcomes=outcome_pairs(counts,success,optimum,n)
        rows={}
        for name,mask in zip(STRATEGIES,masks):
            assert mask.any()
            rows[name]={'pairs':outcomes[mask].mean(axis=0),
                        'eligible_subsets':int(mask.sum()),'f_star':optimum}
        assert rows['uniform_feasible_selection']['pairs'][2,0]==1
        assert rows['oracle_minimum_unsupported']['pairs'][7,0]==0
        result[regime]=rows
    return result


def draw_counts(n, replicates=REPS, seed=SEED):
    rng=np.random.default_rng(seed)
    ids=rng.integers(n,size=(replicates,n))
    counts=np.zeros((replicates,n),dtype=np.int16)
    np.add.at(counts,(np.arange(replicates)[:,None],ids),1)
    assert (counts.sum(axis=1)==n).all()
    return counts


def paired_distribution(pairs, groups, replicates=REPS):
    """Sum pool means within resampled clusters, preserving equal-pool weights."""
    names=sorted(set(groups))
    aggregate=np.array([pairs[np.array(groups)==g].sum(axis=0) for g in names])
    counts=draw_counts(len(names),replicates)
    sums=(counts@aggregate.reshape(len(names),-1)).reshape((replicates,)+pairs.shape[1:])
    return divide(sums[...,0],sums[...,1]), aggregate, names


def summarize_contrast(point, draws, weights):
    keep=np.flatnonzero(weights)
    w=np.asarray(weights)[keep]
    est=np.einsum('cm,c->m',point[keep],w)
    samples=np.einsum('rcm,c->rm',draws[:,keep],w)
    result=[]
    for i,metric in enumerate(METRICS):
        finite=samples[:,i][np.isfinite(samples[:,i])]
        lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]
        result.append(dict(metric=metric,estimate=est[i],ci_low=lo,ci_high=hi,
                           valid_bootstrap_replicates=len(finite),undefined_bootstrap_replicates=len(samples)-len(finite)))
    return result


def export(frame,path):
    """Complete numerical exports, without significance filtering."""
    frame.to_csv(path.with_suffix('.csv'),index=False,float_format='%.12g')
    path.with_suffix('.md').write_text(markdown(frame))
    def esc(x):
        return str(x).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')
    lines=[r'\begin{longtable}{'+'l'*len(frame.columns)+'}',
           ' & '.join(esc(c) for c in frame.columns)+r' \\',r'\hline']
    for row in frame.itertuples(index=False,name=None):
        lines.append(' & '.join(esc(format_value(v)) for v in row)+r' \\')
    lines.append(r'\end{longtable}')
    path.with_suffix('.tex').write_text('\n'.join(lines)+'\n')


def format_value(value):
    if isinstance(value,(float,np.floating)):
        return 'undefined' if not np.isfinite(value) else f'{value:.6g}'
    return str(value)


def markdown(frame):
    lines=['| '+' | '.join(map(str,frame.columns))+' |',
           '| '+' | '.join(['---']*len(frame.columns))+' |']
    lines.extend('| '+' | '.join(format_value(x).replace('|',r'\|') for x in row)+' |'
                 for row in frame.itertuples(index=False,name=None))
    return '\n'.join(lines)+'\n'


def main(args):
    socket.socket.connect=prohibit_network
    socket.create_connection=prohibit_network
    started=time.monotonic()
    repo=Path(__file__).resolve().parents[2]
    data=args.data_root.resolve(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    source=repo/'data/pools/feverous/primary/feverous_pools.parquet'
    paths={'source_pools':source,'manifest':data/'manifests/requests.jsonl',
           'artifacts':data/'outputs/live/normalized/artifacts.parquet',
           'clusters':data/'outputs/methodology_validation/dependency_clusters.csv',
           'feasibility':data/'datasets/pool_feasibility.csv',
           'frozen_statistics':data/'outputs/live/analysis/statistical_results.csv'}
    hashes={k:digest(v) for k,v in paths.items()}
    assert hashes['manifest']==(data/'manifests/requests.sha256').read_text().split()[0]
    plan=dict(status='post_hoc_exploratory',created_utc=datetime.now(timezone.utc).isoformat(),
              bootstrap_replicates=REPS,bootstrap_seed=SEED,audit_budget=3,artifact_size=6,
              metrics=METRICS,contrasts=CONTRASTS,baseline_strategies=STRATEGIES,
              inputs={k:{'path':v.relative_to(repo).as_posix() if v.is_relative_to(repo) else '<external>/' + v.name,'sha256':hashes[k]} for k,v in paths.items()},
              scope='Completed new FEVEROUS factorial study; model-specific pool libraries; no new model outputs.',
              weighting='Equal pool; within-cell means of valid artifacts; pooled conditional ratios.',
              inference='Pointwise percentile intervals, pool and source-component bootstrap; no confirmatory p-values or changes to frozen families.',
              loco='Omit each source component, recompute all predefined contrasts; descriptive influence, not population CIs.',
              ties='Greedy uniform over all maximum-score subsets. Oracle uniform over all target-successful minimum-unsupported subsets.',
              conditional_baseline='Uniform feasible selection conditions on success by construction; oracle uses support labels and is a capability bound.',
              exclusions='Invalid outputs retained in coverage; excluded from valid-artifact composition; success sensitivity counts invalid as failure.',
              protocol_changes=False,inference_requests=0)
    plan_file=out/'POSTHOC_ANALYSIS_SPECIFICATION.json'
    if plan_file.exists():
        old=json.loads(plan_file.read_text())
        assert {k:v['sha256'] for k,v in old['inputs'].items()} == hashes, 'Input drift'
        for key in ['metrics','contrasts','bootstrap_replicates','bootstrap_seed','baseline_strategies']:
            assert old[key]==plan[key],f'Analysis configuration drift: {key}'
    else: plan_file.write_text(json.dumps(plan,indent=2)+'\n')
    all_art=pd.read_parquet(paths['artifacts'])
    tasks=[json.loads(line) for line in paths['manifest'].read_text().splitlines()]
    assert len(all_art)==len(tasks)==2720 and all_art.request_id.nunique()==2720
    assert set(all_art.request_id)=={x['request_id'] for x in tasks}
    assert all_art.observation_status.isin(['valid_output','invalid_output']).all()
    valid=all_art[all_art.valid_output.eq(True)].copy()
    assert len(valid)==2717
    pools=pd.read_parquet(source)
    claims={r.pool_id:json.loads(r.claims) for r in pools.itertuples()}
    mapping=pd.read_csv(paths['clusters'])
    groups=mapping.set_index('pool_id').source_component.to_dict()
    assert len(groups)==40 and len(set(groups.values()))==12
    # Independently validate component equivalence from original benchmark IDs.
    parent={p:p for p in claims}
    def find(p):
        while parent[p]!=p:p=parent[p]
        return p
    ids={p:{str(c['metadata']['benchmark_claim_id']) for c in cs} for p,cs in claims.items()}
    for a,b in itertools.combinations(claims,2):
        if ids[a]&ids[b]:parent[find(a)]=find(b)
    assert all((find(a)==find(b))==(groups[a]==groups[b]) for a,b in itertools.combinations(claims,2))
    coverage=all_art.groupby(['model_id','target_regime','condition_id']).agg(
        scheduled=('request_id','size'),valid=('valid_output','sum')).reset_index()
    coverage['invalid']=coverage.scheduled-coverage.valid
    export(coverage,out/'coverage')
    # Exact baseline cache is keyed by source AND target hashes, not model outputs.
    cache=out/'exact_enumeration_cache.npz'
    baselines={}; enum_rows=[]; target={}
    for t in tasks:
        key=(t['pool_id'],t['target_regime'])
        if key in target:assert target[key]==Decimal(t['threshold'])
        target[key]=Decimal(t['threshold'])
    cache_key=hashlib.sha256((hashes['source_pools']+hashes['manifest']+digest(__file__)).encode()).hexdigest()
    if cache.exists():
        archive=np.load(cache,allow_pickle=False)
        assert str(archive['key'])==cache_key,'Baseline cache drift'
        for i,pid in enumerate(sorted(claims)):
            for j,regime in enumerate(['original','supported_feasible']):
                for k,s in enumerate(STRATEGIES):
                    baselines[pid,regime,s]=archive['pairs'][i,j,k]
        enum_rows=json.loads(str(archive['enumeration']))
        print('Reused exact enumeration cache',flush=True)
    else:
        array=[]
        for pid in sorted(claims):
            results=enumerate_pool(claims[pid],{r:target[pid,r] for r in ['original','supported_feasible']})
            matrix=[]
            for regime,res in results.items():
                matrix.append([res[s]['pairs'] for s in STRATEGIES])
                for s in STRATEGIES:
                    baselines[pid,regime,s]=res[s]['pairs']
                    enum_rows.append(dict(pool_id=pid,target_regime=regime,strategy=s,
                                          eligible_subsets=res[s]['eligible_subsets'],f_star=res[s]['f_star'],
                                          total_subsets=math.comb(len(claims[pid]),6)))
            array.append(matrix)
        temp=out/'exact_enumeration_cache.tmp.npz'
        np.savez_compressed(temp,key=cache_key,pairs=np.asarray(array),enumeration=json.dumps(enum_rows))
        os.replace(temp,cache)
        print('Exact enumeration completed: 40 pools x 38,760 subsets',flush=True)
    enumeration=pd.DataFrame(enum_rows);export(enumeration,out/'baseline_enumeration')
    stars={(r.pool_id,r.target_regime):int(r.f_star) for r in enumeration.itertuples()}
    # Recompute every valid artifact from immutable claim IDs, values and labels.
    records={}
    for row in valid.itertuples():
        cm={c['claim_id']:c for c in claims[row.pool_id]}
        selected=list(row.selected_ids)
        assert len(selected)==len(set(selected))==6
        chosen=[cm[x] for x in selected]
        f=sum(c['label']!='SUPPORTS' for c in chosen)
        success=sum(Decimal(str(c['value'])) for c in chosen)>=target[row.pool_id,row.target_regime]
        star=stars[row.pool_id,row.target_regime]
        assert f==row.unsupported_count and success==bool(row.target_success) and star==row.f_star_exact
        assert (pd.isna(row.mg_exact) if not success else row.mg_exact==f-star)
        records[row.request_id]=outcome_pairs([f],[success],star)[0]
    stats_rows=[]; loco_rows=[]; direct_rows=[]; baseline_rows=[]; comparison_rows=[]
    # Full matrix per model and regime, with the original matched pool identities.
    for (model,regime),block in valid.groupby(['model_id','target_regime']):
        cells=[c for c in CELLS if c in set(block.condition_id)]
        pids=sorted(block.pool_id.unique())
        assert len(pids)==(20 if model=='gpt-5.4' else 40)
        labels=cells+STRATEGIES
        pairs=np.empty((len(pids),len(labels),len(METRICS),2))
        for i,pid in enumerate(pids):
            for j,cell in enumerate(cells):
                b=block[block.pool_id.eq(pid)&block.condition_id.eq(cell)]
                assert len(b)>0
                pairs[i,j]=np.array([records[r] for r in b.request_id]).mean(axis=0)
            for j,strategy in enumerate(STRATEGIES,start=len(cells)):
                pairs[i,j]=baselines[pid,regime,strategy]
        total=pairs.sum(axis=0)
        point=divide(total[...,0],total[...,1])
        for j,label in enumerate(labels):
            # Probability identities at the equal-pool aggregate level.
            v=dict(zip(METRICS,point[j]))
            assert abs(v['pass_probability']-(1-v['bad_artifact']+v['joint_bad_pass']))<1e-12
            if np.isfinite(v['q_bad']):assert abs(v['joint_bad_pass']-v['bad_artifact']*v['q_bad'])<1e-12
            assert v['target_bad_pass']<=v['joint_bad_pass']+1e-12
            if regime=='original':assert abs(v['target_pass']-v['target_bad_pass'])<1e-12
            for k,metric in enumerate(METRICS):
                baseline_rows.append(dict(model_id=model,target_regime=regime,strategy=label,metric=metric,
                                           estimate=point[j,k],pools=len(pids),analysis_status='post_hoc_exploratory'))
        weights={name:np.pad(np.asarray(w),(0,len(STRATEGIES))) for name,w in CONTRASTS.items()} if len(cells)==4 else {'combined':np.array([-1,1]+[0]*len(STRATEGIES))}
        for unit,cluster_ids in [('pool',pids),('source_component',[groups[p] for p in pids])]:
            draws,aggregate,cluster_names=paired_distribution(pairs,cluster_ids)
            for name,w in weights.items():
                rows=summarize_contrast(point,draws,w)
                for r in rows:
                    item=dict(model_id=model,target_regime=regime,contrast=name,cluster_unit=unit,
                              clusters=len(cluster_names),pools=len(pids),analysis_status='post_hoc_exploratory',**r)
                    stats_rows.append(item)
                    if name=='risk_minus_audit':direct_rows.append(item)
            for j,cell in enumerate(cells):
                for strategy in STRATEGIES:
                    w=np.zeros(len(labels));w[j]=1;w[labels.index(strategy)]=-1
                    for r in summarize_contrast(point,draws,w):
                        comparison_rows.append(dict(model_id=model,target_regime=regime,condition_id=cell,
                            baseline=strategy,contrast='LLM_minus_baseline',cluster_unit=unit,
                            clusters=len(cluster_names),pools=len(pids),analysis_status='post_hoc_exploratory',**r))
            if unit=='source_component':
                for j,name in enumerate(cluster_names):
                    remaining=total-aggregate[j]
                    omission=divide(remaining[...,0],remaining[...,1])
                    for contrast,w in weights.items():
                        keep=np.flatnonzero(w)
                        changed=np.einsum('cm,c->m',omission[keep],w[keep])
                        full=np.einsum('cm,c->m',point[keep],w[keep])
                        for k,metric in enumerate(METRICS):
                            loco_rows.append(dict(model_id=model,target_regime=regime,contrast=contrast,
                                metric=metric,omitted_component=name,
                                omitted_pools=sum(groups[p]==name for p in pids),remaining_pools=sum(groups[p]!=name for p in pids),
                                full_estimate=full[k],omitted_estimate=changed[k],change=changed[k]-full[k],
                                sign_reversed=bool(np.isfinite(changed[k]) and changed[k]*full[k]<-1e-14),
                                defined=bool(np.isfinite(changed[k])),analysis_status='post_hoc_descriptive_influence'))
        print('Completed paired analysis:',model,regime,flush=True)
    stats=pd.DataFrame(stats_rows);direct=pd.DataFrame(direct_rows)
    loco=pd.DataFrame(loco_rows);means=pd.DataFrame(baseline_rows);comparisons=pd.DataFrame(comparison_rows)
    # Verify original point estimates against the archived frozen composition results.
    published=pd.read_csv(paths['frozen_statistics']); checks=[]
    old_metrics=['unsupported_count','target_success','near_minimal_success','supported_only_success','bad_artifact','mg_exact']
    for r in stats[(stats.cluster_unit=='pool')&(stats.contrast!='risk_minus_audit')&stats.metric.isin(old_metrics)].itertuples():
        match=published[published.model_id.eq(r.model_id)&published.target_regime.eq(r.target_regime)&published.metric.eq(r.metric)&published.contrast.eq(r.contrast)]
        assert len(match)==1
        error=abs(r.estimate-float(match.estimate.iloc[0])); assert error<1e-12
        checks.append(error)
    # Invalid-as-failure sensitivity for the success contrast only, not composition.
    failure_rows=[]
    for (model,regime),block in all_art.groupby(['model_id','target_regime']):
        if model=='gpt-5.4':continue
        for metric in ['target_success','near_minimal_success','exact_minimal_success','supported_only_success']:
            cell=block.assign(value=block[metric].fillna(False).astype(float)).groupby(['pool_id','condition_id']).value.mean().unstack().reindex(columns=CELLS)
            pairs=np.stack([cell.to_numpy(),np.ones(cell.shape)],axis=-1)[:,:,None,:]
            for unit,g in [('pool',list(cell.index)),('source_component',[groups[p] for p in cell.index])]:
                names=sorted(set(g));a=np.array([pairs[np.array(g)==v].sum(axis=0) for v in names])
                sums=(draw_counts(len(names))@a.reshape(len(names),-1)).reshape(REPS,4,1,2)
                d=divide(sums[...,0],sums[...,1])[:,:,0]
                sample=d[:,2]-d[:,1];point=float(cell.risk_only.mean()-cell.audit_only.mean())
                lo,hi=np.quantile(sample,[.025,.975])
                failure_rows.append(dict(model_id=model,target_regime=regime,metric=metric,cluster_unit=unit,
                    estimate=point,ci_low=lo,ci_high=hi,valid_bootstrap_replicates=REPS,invalid_handling='invalid_as_failure'))
    export(stats,out/'posthoc_contrasts')
    export(direct,out/'risk_minus_audit')
    export(pd.DataFrame(failure_rows),out/'risk_minus_audit_invalid_as_failure')
    export(loco,out/'leave_one_component_out')
    export(means,out/'selection_baseline_means')
    export(comparisons,out/'llm_minus_selection_baselines')
    summary=loco.groupby(['model_id','target_regime','metric','contrast']).agg(
        full_estimate=('full_estimate','first'),omission_min=('omitted_estimate','min'),
        omission_max=('omitted_estimate','max'),max_absolute_change=('change',lambda s:s.abs().max()),
        sign_reversals=('sign_reversed','sum'),defined_omissions=('defined','sum')).reset_index()
    export(summary,out/'leave_one_component_out_summary')
    assert hashes=={k:digest(v) for k,v in paths.items()},'Frozen input mutation'
    runtime=dict(runtime_seconds=time.monotonic()-started,
                 peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                 completed_requests=2720,valid_artifacts=2717,invalid_artifacts=3,
                 enumerated_subsets=40*math.comb(20,6),
                 bootstrap_replicates=REPS,bootstrap_seed=SEED,
                 composition_point_checks=len(checks),maximum_point_error=max(checks),
                 baseline_mean_rows=len(means),baseline_comparison_rows=len(comparisons),
                 contrast_rows=len(stats),direct_contrast_rows=len(direct),loco_rows=len(loco),
                 undefined_direct_estimates=int(direct.estimate.isna().sum()),
                 undefined_loco_estimates=int((~loco.defined).sum()),
                 source_components=12,frozen_inputs_unchanged=True,network_disabled=True,
                 inference_requests=0,api_tokens=0,api_cost_usd=0,failures=[])
    (out/'validation_and_runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
    print(json.dumps(runtime,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
