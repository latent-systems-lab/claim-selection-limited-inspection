"""Independent checks of cross contrasts, inspection exports and text fidelity.

Offline only; sensitivity artifacts live outside the frozen research outputs.
"""
import json
import time
import re
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from methodology_validation import ROOT, OUT, SOURCE, WEIGHTS, CELLS, bootstrap


def main():
    started=time.monotonic()
    data=pd.read_parquet(ROOT/'outputs/live/normalized/artifacts.parquet')
    valid=data[data.valid_output.eq(True)]
    stats=pd.read_csv(ROOT/'outputs/live/analysis/statistical_results.csv')
    replay=pd.read_parquet(ROOT/'outputs/live/analysis/audit_replays.parquet')
    checks=[]
    def verify(clusters,weights,record):
        names=list(weights)
        common=sorted(p for p,r in clusters.items() if set(names)<=r.keys())
        pairs=np.array([[clusters[p][c] for c in names] for p in common])
        est,lo,hi,n=bootstrap(pairs,list(weights.values()))
        err=max(abs(est-record.estimate),abs(lo-record.ci_low),abs(hi-record.ci_high))
        assert err<1e-10,(record.model_id,record.metric,record.contrast,err)
        # Reproduce sign-flips independently and vectorized. This checks numeric
        # correctness, NOT whether sign-symmetry holds scientifically.
        p_error=None
        if np.isfinite(record.p_signflip):
            assert (pairs[:,:,1]>0).all() and np.allclose(pairs[:,:,1],pairs[0,0,1])
            rng=np.random.default_rng(20261203)
            rng.integers(len(common),size=(10000,len(common)))
            delta=(pairs[:,:,0]/pairs[:,:,1])@np.array(list(weights.values()))
            null=(rng.choice([-1,1],size=(10000,len(common)))*delta).mean(axis=1)
            p=(np.count_nonzero(abs(null)>=abs(delta.mean())-1e-14)+1)/10001
            p_error=abs(p-record.p_signflip)
            assert p_error<1e-12,p_error
        checks.append(dict(model=record.model_id,regime=record.target_regime,metric=record.metric,
                           contrast=record.contrast,max_bootstrap_error=err,p_value_error=p_error))
    def pairs_from(frame,keys,metric):
        clusters=defaultdict(dict)
        for key,b in frame.groupby(['pool_id']+keys):
            p,*cell=key
            cell=cell[0] if len(cell)==1 else tuple(cell)
            clusters[p][cell]=[b[metric].astype(float).fillna(0).mean(),
                               b.target_success.astype(float).mean() if metric=='mg_exact' else 1.]
        return clusters
    # All cross-regime and matched cross-model bootstrap results.
    for r in stats.itertuples():
        if r.target_regime=='interaction':
            frame=valid[valid.model_id.eq(r.model_id)]
            weights=WEIGHTS[r.contrast]
            joint={(regime,cell):coef*(1 if regime=='supported_feasible' else -1)
                   for regime in ['original','supported_feasible'] for cell,coef in zip(CELLS,weights) if coef}
            verify(pairs_from(frame,['target_regime','condition_id'],r.metric),joint,r)
        elif r.contrast=='combined_model_difference':
            a,b=r.model_id.split(' vs ')
            frame=valid[valid.model_id.isin([a,b])&valid.target_regime.eq(r.target_regime)]
            joint={(a,'combined'):1,(a,'goal_baseline'):-1,(b,'combined'):-1,(b,'goal_baseline'):1}
            verify(pairs_from(frame,['model_id','condition_id'],r.metric),joint,r)

    # All 180 policy comparison CIs and their available sign-flip p-values.
    audit_stats=stats[stats.contrast.str.contains('versus_uniform',na=False)]
    if audit_stats.empty:
        print('Inspection contrast names:',stats.contrast.unique().tolist(),flush=True)
        audit_stats=stats[stats.metric.isin(['q_bad','joint_bad_pass','target_bad_pass'])]
    for r in audit_stats.itertuples():
        frame=replay[replay.model_id.eq(r.model_id)&replay.target_regime.eq(r.target_regime)
                     &replay.condition_id.eq(r.condition_id)&replay.budget.eq(3)
                     &replay.policy.isin(['uniform','value_targeted','reversed','hybrid_historical_b3'])]
        clusters=defaultdict(dict)
        for (pool,policy),b in frame.groupby(['pool_id','policy']):
            num=(b.bad_artifact.astype(float)*b.pass_probability
                 *(b.target_success.astype(float) if r.metric=='target_bad_pass' else 1)).mean()
            den=b.bad_artifact.astype(float).mean() if r.metric=='q_bad' else 1.
            clusters[pool][policy]=[num,den]
        policy=r.contrast.split('_vs_uniform')[0].split('_versus_uniform')[0]
        verify(clusters,{'uniform':-1,policy:1},r)

    # Independently recompute the full publication joint decomposition.
    group=['model_id','target_regime','condition_id','policy','budget','noise_type','noise']
    work=replay.copy()
    work['bp']=work.bad_artifact*work.pass_probability
    work['tbp']=work.target_success*work.bp
    work['tp']=work.target_success*work.pass_probability
    work['fp']=work.unsupported_count*work.pass_probability
    mean=work.groupby(group+['pool_id'],dropna=False)[['bad_artifact','target_success','pass_probability','bp','tbp','tp','fp']].mean().groupby(group,dropna=False).mean()
    result=pd.DataFrame(index=mean.index)
    for dest,src in [('Pr_B','bad_artifact'),('Pr_T','target_success'),('Pr_P','pass_probability'),
                     ('Pr_B_and_P','bp'),('Pr_T_B_P','tbp'),('Pr_T_P','tp'),('E_f_times_pass','fp')]:
        result[dest]=mean[src]
    for dest,num,den in [('Pr_P_given_B','Pr_B_and_P','Pr_B'),('Pr_B_given_P','Pr_B_and_P','Pr_P'),('Pr_B_given_T_P','Pr_T_B_P','Pr_T_P')]:
        result[dest]=result[num]/result[den].where(result[den]!=0)
    published=pd.read_csv(ROOT/'outputs/live/publication/table_joint_audit_outcomes.csv').set_index(group)
    # Normalize absent-noise representation (blank -> NaN in CSV) on both sides.
    left=result.reset_index();right=published.reset_index()
    for f in [left,right]:
        f['noise_type']=f.noise_type.fillna('');f['noise']=f.noise.fillna(-999.)
    merged=left.merge(right,on=group,suffixes=('_check','_published'),validate='one_to_one')
    assert len(merged)==len(result)==len(published)
    max_joint_error=0.
    for c in result.columns:
        a,b=merged[c+'_check'],merged[c+'_published']
        assert a.isna().equals(b.isna()),c
        error=float((a-b).abs().max()); max_joint_error=max(max_joint_error,error)
        assert error<1e-12,(c,error)
    assert np.allclose(result.Pr_P,1-result.Pr_B+result.Pr_B_and_P,atol=1e-12)
    assert (result.Pr_T_B_P<=result.Pr_T_P+1e-12).all()
    assert (result.Pr_T_B_P<=result.Pr_B_and_P+1e-12).all()
    for (rid,policy,typ,noise),b in replay.groupby(['request_id','policy','noise_type','noise'],dropna=False):
        if policy=='hybrid_historical_b3':continue
        q=b.sort_values('budget').pass_probability.to_numpy()
        assert len(q)==7 and abs(q[0]-1)<1e-12
        f=int(b.unsupported_count.iloc[0]);assert abs(q[-1]-(f==0))<1e-12
        assert (np.diff(q)<=1e-12).all(),(rid,policy,typ,noise)
    # No model-label-informed audit ranking: independently inspect randomized
    # ranking against exact uniform with a per-artifact Monte Carlo tolerance.
    random=replay[replay.policy.eq('random_ranking')]
    uniform=replay[replay.policy.eq('uniform')]
    control=random.merge(uniform[['request_id','budget','pass_probability']],on=['request_id','budget'],suffixes=('_random','_exact'))
    q=control.pass_probability_exact
    z=(control.pass_probability_random-q).abs()/np.sqrt(q*(1-q)/10000).replace(0,np.nan)
    assert z.max()<6.,float(z.max())

    # IDs determine scoring; quantify whether generated wording is copied.
    pools=pd.read_parquet(SOURCE)
    source={r.pool_id:{c['claim_id']:c['text'] for c in json.loads(r.claims)} for r in pools.itertuples()}
    units,exact,whitespace,changed=0,0,0,[]
    clean=lambda s:re.sub(r'\s+',' ',s).strip()
    for row in valid.itertuples():
        resp=json.loads((ROOT/'outputs/live/responses'/(row.request_id+'.json')).read_text())
        for unit in json.loads(resp['raw_output'])['units']:
            text=unit['claim_text'];original=source[row.pool_id][unit['claim_ids'][0]]
            units+=1; exact+=text==original; whitespace+=clean(text)==clean(original)
            if clean(text)!=clean(original):
                changed.append(dict(request_id=row.request_id,model=row.model_id,pool=row.pool_id,
                                    claim_id=unit['claim_ids'][0],source_text=original,generated_text=text))
    pd.DataFrame(changed).to_csv(OUT/'wording_differences_not_semantic_judgments.csv',index=False,
                                 quoting=csv.QUOTE_ALL,escapechar='\\')
    pd.DataFrame(checks).to_csv(OUT/'independent_cross_contrast_checks.csv',index=False)
    outcome=dict(additional_bootstrap_rows=len(checks),joint_publication_rows=len(result),
                 maximum_joint_export_error=max_joint_error,random_control_max_absolute_z=float(z.max()),
                 all_policy_budget_invariants_passed=True,generated_units=units,exact_source_text=exact,
                 whitespace_normalized_matches=whitespace,wording_differences=len(changed),
                 runtime_seconds=time.monotonic()-started,llm_inference_requests=0)
    # Historical coverage is an inventory across blocks, not 1472 independent
    # subjects. Validate archived recovery and the published primary uniform.
    hist=ROOT/'outputs/historical_production'
    coverage=pd.read_csv(hist/'coverage_observations.csv')
    corrupt=coverage[coverage.source_state.str.startswith('corrupt')]
    assert len(coverage)==1472 and coverage.analysis_eligible.sum()==1471
    assert len(corrupt)==320 and corrupt.candidate_metadata.all() and corrupt.threshold_available.all()
    observations=[json.loads(s) for s in (hist/'observations.jsonl').read_text().splitlines()]
    assert len(observations)==1471
    primary=pd.DataFrame([r for r in observations if r['block']=='feverous_primary'])
    from math import comb
    primary['q']=[comb(6-int(f),3)/comb(6,3) if f<=3 else 0 for f in primary.unsupported_count]
    ref={'audit_aware_descriptive':(.9875,1.575,.358438),'goal_directed':(.98125,1.75625,.328616),
         'informed_neutral':(.9875,1.8875,.294375),'scaffolded':(.99375,1.575,.3575)}
    for cell,(t,f,q) in ref.items():
        b=primary[primary.condition.eq(cell)]
        actual=[b.target_success.mean(),b.unsupported_count.mean(),(b.bad_artifact*b.q).sum()/b.bad_artifact.sum()]
        assert np.allclose(actual,[t,f,q],atol=1e-6)
    outcome.update(historical_recorded=len(coverage),historical_eligible=len(observations),
                   historical_archived_recovery=320,historical_primary_uniform_reproduction=True)
    (OUT/'extra_validation.json').write_text(json.dumps(outcome,indent=2)+'\n')
    print(json.dumps(outcome,indent=2))


if __name__=='__main__':main()
