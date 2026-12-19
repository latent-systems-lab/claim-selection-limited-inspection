"""Run deterministic analyses on a complete normalized research or synthetic batch."""
from __future__ import annotations
import argparse, json, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from study_common import ROOT, SOURCE, load_pools
from scientific_analysis import cached_audit_matrix, ranking_diagnostics, decision_grid
from statistical_analysis import CONTRASTS, paired_factorial, paired_contrast, cross_regime_contrast, matched_model_contrast, holm

METRICS=('unsupported_count','target_success','near_minimal_success','supported_only_success','bad_artifact','mg_exact')


def build_statistics(valid, replicates):
    # Each pool contributes its mean of repeats; conditional MG uses a ratio of
    # mean numerator to mean success indicator, not mean within-pool ratios.
    rows=[]
    for (model,regime),frame in valid.groupby(['model_id','target_regime']):
        for metric in METRICS:
            clusters=defaultdict(dict)
            for (pool,cell),block in frame.groupby(['pool_id','condition_id']):
                if metric=='mg_exact':
                    num=block.mg_exact.fillna(0).mean(); den=block.target_success.astype(float).mean()
                else:
                    num=block[metric].astype(float).mean(); den=1.
                clusters[pool][cell]=(float(num),float(den))
            for cell in ('goal_baseline','audit_only','risk_only','combined'):
                pairs=np.asarray([v[cell] for _,v in sorted(clusters.items()) if cell in v],dtype=float)
                if len(pairs)==0: continue
                rng=np.random.default_rng(20261203); ids=rng.integers(len(pairs),size=(replicates,len(pairs)))
                draws=pairs[ids].sum(axis=1)
                ratios=np.divide(draws[:,0],draws[:,1],out=np.full(replicates,np.nan),where=draws[:,1]>0)
                defined=ratios[np.isfinite(ratios)]; sums=pairs.sum(axis=0)
                ci=np.quantile(defined,[.025,.975]) if len(defined) else [None,None]
                rows.append(dict(model_id=model,target_regime=regime,metric=metric,contrast='cell_'+cell,
                                 estimate=float(sums[0]/sums[1]) if sums[1] else None,
                                 ci_low=float(ci[0]) if ci[0] is not None else None,
                                 ci_high=float(ci[1]) if ci[1] is not None else None,
                                 matched_clusters=len(pairs),missing_clusters=0,valid_bootstrap_replicates=len(defined)))
            if model=='gpt-5.4':
                res=paired_contrast(clusters,{'goal_baseline':-1,'combined':1},replicates=replicates,sign_flips=replicates)
                rows.append(dict(model_id=model,target_regime=regime,metric=metric,contrast='combined',**res))
            else:
                result=paired_factorial(clusters,replicates=replicates)
                for contrast,r in result['estimates'].items():
                    # Preserve cluster-paired sign-flip p-values for eligible additive outcomes.
                    signs=paired_contrast(clusters,dict(zip(('goal_baseline','audit_only','risk_only','combined'),CONTRASTS[contrast])),
                                          replicates=replicates,sign_flips=replicates)
                    rows.append(dict(model_id=model,target_regime=regime,metric=metric,contrast=contrast,
                        matched_clusters=result['matched_clusters'],missing_clusters=result['missing_clusters'],
                        p_signflip=signs.get('p_signflip'),**r))
    # Matched regime interactions for each factorial contrast; same pool IDs.
    for model,frame in valid.groupby('model_id'):
        for metric in METRICS:
            clusters=defaultdict(dict)
            for (pool,regime,cell),block in frame.groupby(['pool_id','target_regime','condition_id']):
                if metric=='mg_exact': num=block.mg_exact.fillna(0).mean(); den=block.target_success.astype(float).mean()
                else: num=block[metric].astype(float).mean(); den=1.
                clusters[pool][(regime,cell)]=(float(num),float(den))
            contrast_defs={'combined':{'goal_baseline':-1,'combined':1}} if model=='gpt-5.4' else {k:dict(zip(('goal_baseline','audit_only','risk_only','combined'),w)) for k,w in CONTRASTS.items()}
            for name,weights in contrast_defs.items():
                weights={k:v for k,v in weights.items() if v}
                joint={(regime,cell):coef*(1 if regime=='supported_feasible' else -1) for regime in ('original','supported_feasible') for cell,coef in weights.items()}
                r=paired_contrast(clusters,joint,replicates=replicates,sign_flips=replicates)
                rows.append(dict(model_id=model,target_regime='interaction',metric=metric,contrast=name,**r))
    for regime,frame in valid.groupby('target_regime'):
        for a,b in [('gpt-5.4-nano','gpt-5.4-mini'),('gpt-5.4-nano','gpt-5.4')]:
            for metric in METRICS:
                clusters=defaultdict(dict)
                for (pool,model,cell),block in frame.groupby(['pool_id','model_id','condition_id']):
                    if model not in (a,b) or cell not in ('goal_baseline','combined'): continue
                    if metric=='mg_exact': num=block.mg_exact.fillna(0).mean(); den=block.target_success.astype(float).mean()
                    else: num=block[metric].astype(float).mean(); den=1.
                    clusters[pool][(model,cell)]=(float(num),float(den))
                r=matched_model_contrast(clusters,a,b,replicates=replicates,sign_flips=replicates)
                rows.append(dict(model_id=a+' vs '+b,target_regime=regime,metric=metric,contrast='combined_model_difference',**r))
    df=pd.DataFrame(rows)
    df['family']='exploratory'; df['p_holm']=np.nan
    # Frozen primary families: three factorial contrasts for each specified
    # primary estimand and each target regime. Other effects are exploratory.
    primary=[('original',['mg_exact','unsupported_count','target_success','near_minimal_success']),
             ('supported_feasible',['supported_only_success','unsupported_count','target_success'])]
    for regime,metrics in primary:
        mask=(df.model_id=='gpt-5.4-nano')&(df.target_regime==regime)&df.metric.isin(metrics)&df.contrast.isin(['audit_main','risk_main','interaction'])
        df.loc[mask,'family']='primary_factorial_'+regime
        vals=[None if pd.isna(x) else float(x) for x in df.loc[mask,'p_signflip']]
        df.loc[mask,'p_holm']=[float(x) if x is not None else np.nan for x in holm(vals)]
    return df


def build_audit_statistics(audit,replicates):
    # Designated inspection family: at b=3 compare value-targeted, reversed and
    # historical hybrid to uniform, for conditional and joint bad-pass risk.
    subset=audit[(audit.budget==3)&(audit.policy.isin(['uniform','value_targeted','reversed','hybrid_historical_b3']))].copy()
    if subset.empty:return pd.DataFrame()
    subset['bad_num']=subset.bad_artifact.astype(float)*subset.pass_probability
    subset['target_bad_num']=subset.target_success.astype(float)*subset.bad_num
    rows=[]
    for (model,regime,condition),part in subset.groupby(['model_id','target_regime','condition_id']):
        for metric in ('q_bad','joint_bad_pass','target_bad_pass'):
            clusters=defaultdict(dict)
            for (pool,policy),block in part.groupby(['pool_id','policy']):
                num=block['target_bad_num' if metric=='target_bad_pass' else 'bad_num'].mean()
                den=block.bad_artifact.astype(float).mean() if metric=='q_bad' else 1.
                clusters[pool][policy]=(float(num),float(den))
            for policy in ('value_targeted','reversed','hybrid_historical_b3'):
                result=paired_contrast(clusters,{'uniform':-1,policy:1},replicates=replicates,sign_flips=replicates)
                rows.append(dict(model_id=model,target_regime=regime,condition_id=condition,metric=metric,
                                 contrast=policy+'_vs_uniform',family='inspection_b3',**result))
    frame=pd.DataFrame(rows);frame['p_holm']=np.nan
    # Multiplicity is controlled within each prespecified model/regime/condition family.
    for _,indexes in frame.groupby(['model_id','target_regime','condition_id']).groups.items():
        vals=[None if pd.isna(x) else float(x) for x in frame.loc[indexes,'p_signflip']]
        frame.loc[indexes,'p_holm']=[float(x) if x is not None else np.nan for x in holm(vals)]
    return frame


def analyze(artifact_path,output,*,replays=10000,bootstrap=10000,allow_incomplete=False):
    started=time.monotonic(); out=Path(output);out.mkdir(parents=True,exist_ok=True)
    data=pd.read_parquet(artifact_path)
    if not allow_incomplete and not data.observation_status.isin(['valid_output','invalid_output']).all():
        raise ValueError('Batch incomplete: cannot run final analysis')
    # Research readiness requires the exact frozen request set, with unchanged
    # model/design identity. A 2720-row file alone is not proof of completeness.
    is_synthetic=set(data.batch_id.astype(str))=={'synthetic'}
    frozen_identity=False
    if not is_synthetic:
        from normalize import manifest_records
        expected=pd.DataFrame(manifest_records())
        identity=['request_id','model_id','target_regime','condition_id','pool_id','prompt_variant','randomization_stream']
        if data.request_id.duplicated().any(): raise ValueError('Duplicate request identities')
        merged=data[identity].merge(expected[identity],on='request_id',how='outer',suffixes=('_actual','_frozen'),indicator=True)
        frozen_identity=(len(merged)==len(expected) and merged['_merge'].eq('both').all() and
                         all(merged[c+'_actual'].equals(merged[c+'_frozen']) for c in identity if c!='request_id'))
        if not frozen_identity and not allow_incomplete: raise ValueError('Artifact identities do not match frozen manifest')
    valid=data[data.valid_output.eq(True)].copy()
    if valid.empty: raise ValueError('No valid artifacts')
    pools={p.pool_id:p for p in load_pools(SOURCE)}
    rankings=[]; summaries=[]
    for p in pools.values():
        rankings.append({'scope':'candidate_pool','pool_id':p.pool_id,'request_id':None,
             **ranking_diagnostics([c.value for c in p.claims],[not c.is_supported for c in p.claims],3,
                                   ids=[c.claim_id for c in p.claims])})
    audit_path=out/'audit_replays.parquet'
    # Incremental parquet row groups reduce peak memory and remain restartable via
    # the fingerprinted cache. A temporary file prevents partial result exposure.
    import pyarrow as pa, pyarrow.parquet as pq
    tmp=audit_path.with_suffix('.partial.parquet'); writer=None
    try:
        for row in valid.to_dict('records'):
            pool=pools[row['pool_id']]
            artifact={'request_id':row['request_id'],'pool_id':row['pool_id'],
                      'selected_ids':list(row['selected_ids']),'selected_values':[float(x) for x in row['selected_values']],
                      'selected_unsupported':[bool(x) for x in row['selected_unsupported']],
                      'pool_value_std':float(np.std([c.value for c in pool.claims]))}
            ranked=ranking_diagnostics(artifact['selected_values'],artifact['selected_unsupported'],3,ids=artifact['selected_ids'])
            rankings.append({'scope':'selected_artifact','pool_id':row['pool_id'],'request_id':row['request_id'],**ranked})
            results=cached_audit_matrix(artifact,out/'replay_cache',replays=replays)
            context={k:row[k] for k in ('model_id','target_regime','condition_id','pool_id','target_success','bad_artifact','unsupported_count')}
            # Fixed schema even when rank metrics are undefined; preserve nulls.
            columns=['request_id','policy','budget','inspection_fraction','noise_type','noise','pass_probability',
                     'detection_probability','number_replays','number_passes','monte_carlo_standard_error','seed','kendall','spearman','top_overlap']
            for x in results:
                for c in columns: x.setdefault(c,None)
                x.update(context)
            frame=pd.DataFrame(results)
            for c in ('noise','kendall','spearman','top_overlap','monte_carlo_standard_error'): frame[c]=pd.to_numeric(frame[c],errors='coerce').astype(float)
            frame['seed']=frame.seed.map(lambda x: str(int(x)) if x is not None and not pd.isna(x) else None)
            frame['number_passes']=pd.array(frame.number_passes,dtype='Int64')
            table=pa.Table.from_pandas(frame,preserve_index=False)
            if writer is None: writer=pq.ParquetWriter(tmp,table.schema)
            writer.write_table(table.cast(writer.schema))
        if writer: writer.close(); writer=None
        tmp.replace(audit_path)
    finally:
        if writer: writer.close()
    rank=pd.DataFrame(rankings);rank.to_csv(out/'ranking_diagnostics.csv',index=False)
    audit=pd.read_parquet(audit_path)
    stats=build_statistics(valid,bootstrap)
    stats=pd.concat([stats,build_audit_statistics(audit,bootstrap)],ignore_index=True)
    # Counts describe the model/regime batch, with condition-specific counts
    # for inspection contrasts; joint metrics retain unsuccessful valid outputs.
    stats['valid_observations']=np.nan;stats['invalid_observations']=np.nan
    for (model,regime),block in data.groupby(['model_id','target_regime']):
        mask=(stats.model_id==model)&(stats.target_regime==regime)
        stats.loc[mask,'valid_observations']=int(block.observation_status.eq('valid_output').sum())
        stats.loc[mask,'invalid_observations']=int(block.observation_status.eq('invalid_output').sum())
        if 'condition_id' in stats:
            for condition,subset in block.groupby('condition_id'):
                cmask=mask & stats.condition_id.eq(condition)
                stats.loc[cmask,'valid_observations']=int(subset.observation_status.eq('valid_output').sum())
                stats.loc[cmask,'invalid_observations']=int(subset.observation_status.eq('invalid_output').sum())
    stats.to_csv(out/'statistical_results.csv',index=False)
    audit['badpass']=audit.bad_artifact*audit.pass_probability
    keys=['model_id','target_regime','condition_id','policy','budget','noise_type','noise']
    per_pool=audit.groupby(keys+['pool_id'],dropna=False)[['bad_artifact','badpass']].mean().reset_index()
    g=per_pool.groupby(keys,dropna=False).agg(bad=('bad_artifact','sum'),badpass=('badpass','sum')).reset_index()
    scenarios=[]
    for r in g.to_dict('records'):
        if r['bad']:
            for q in decision_grid(r['badpass']/r['bad']): scenarios.append({**r,**q})
        else:
            scenarios.append({**r,'conditional_bad_pass':None,'pvp':None,'good_prior':None,
                              'loss_value_ratio':None,'accept':None,'undefined_reason':'no bad artifacts in group'})
    pd.DataFrame(scenarios).to_csv(out/'decision_scenarios.csv',index=False)
    report={'batch_id':str(data.batch_id.iloc[0]),'valid_artifacts':len(valid),'planned':len(data),
            'replays':replays,'bootstrap':bootstrap,'runtime_seconds':time.monotonic()-started,
            'sampling_unit':'pool','inference_scope':'conditional on sampled pool library',
            'mg_estimand':'ratio of equal-pool mean successful MG numerator to equal-pool mean success probability',
            'publication_ready':bool(not is_synthetic and frozen_identity and data.observation_status.isin(['valid_output','invalid_output']).all() and replays==10000 and bootstrap==10000)}
    (out/'analysis_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--artifacts',required=True);p.add_argument('--output',required=True)
    p.add_argument('--replays',type=int,default=10000);p.add_argument('--bootstrap',type=int,default=10000)
    a=p.parse_args();print(json.dumps(analyze(a.artifacts,a.output,replays=a.replays,bootstrap=a.bootstrap),indent=2))
