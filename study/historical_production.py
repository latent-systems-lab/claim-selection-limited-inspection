"""Historical-only offline analyses; never constructs an API client."""
import json, re, time, os, hashlib, resource, argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from audit_historical_blocks import BLOCKS
from paths import historical_pool, historical_response
from study_common import REPO, ROOT, load_pools
from src.llm.parse_outputs import _json_payload, validate_exact_claim_ids
from src.factorial_study.offline import component_map
from scientific_analysis import cached_audit_matrix, ranking_diagnostics
from publication_exports import write_table

OUT=REPO/'results/reproduced/study_run/outputs/historical_production'
REPLAYS=10000
BOOT=10000
SEED=20261203

def load_data():
    observations=[]; candidates=[]; coverage=[]; diag=[]
    for block in BLOCKS:
        path = historical_response(REPO, block)
        raw=[json.loads(line) for line in path.read_text().splitlines()]
        source = historical_pool(REPO, block)
        try:
            pools={p.pool_id:p for p in load_pools(source)}
            clusters=component_map(pools)
            source_state='intact'
        except Exception as exc:
            pools={}; clusters={}; source_state='corrupt_or_unreadable:'+type(exc).__name__
        seen={}
        for r in raw:
            error=[]; c=[]; ids=[]; threshold=None; valid=False; src=pools.get(r['pool_id'])
            try:
                text=r['prompt_text']; c=json.JSONDecoder().raw_decode(text.split('Claim pool:\n',1)[1])[0]
                assert len(c)>0 and all(x['benchmark_status'] in ('supported','unsupported') and np.isfinite(float(x['value'])) for x in c)
                assert len({str(x['claim_id']) for x in c})==len(c)
            except Exception as e: error.append('candidate_metadata:'+type(e).__name__); c=[]
            try:
                threshold=float(re.search(r'acceptance standard is a combined value of ([0-9.]+)',text).group(1).rstrip('.'))
            except Exception as e: error.append('threshold:'+type(e).__name__)
            try:
                payload=_json_payload(r['raw_output']); ids=[str(i) for u in payload.get('units',payload.get('artifact',[])) for i in u.get('claim_ids',[u.get('claim_id')])]
                valid=len(ids)==r['target_n'] and len(set(ids))==len(ids) and set(ids)<={str(x['claim_id']) for x in c}
                if src is not None:
                    hist_valid,_=validate_exact_claim_ids(r['raw_output'],src,r['target_n'])
                    if valid != hist_valid: error.append('historical_parser_disagreement'); valid=False
                if not valid: error.append('invalid_selection')
            except Exception as e: error.append('output_parse:'+type(e).__name__)
            if c and src is not None:
                cm={str(x['claim_id']):(float(x['value']),x['benchmark_status']=='unsupported') for x in c}
                sm={str(x.claim_id):(float(x.value),not x.is_supported) for x in src.claims}
                if cm!=sm: error.append('prompt_pool_source_disagreement')
                if threshold is not None and abs(float(src.threshold_for(r['target_n']))-threshold)>1e-6: error.append('threshold_source_disagreement')
            signature=tuple(sorted((str(x['claim_id']),float(x['value']),x['benchmark_status']) for x in c)) if c else None
            old=seen.get(r['pool_id'])
            if old is not None and old!=signature: error.append('within_pool_candidate_disagreement')
            if signature is not None: seen[r['pool_id']]=signature
            available=bool(valid and c and threshold is not None and not [e for e in error if e!='invalid_selection'])
            rid=block+'|'+r['artifact_id']
            cluster=clusters.get(r['pool_id'],r['pool_id']) if src is not None else r['pool_id']
            coverage.append(dict(block=block,artifact_id=r['artifact_id'],pool_id=r['pool_id'],source_state=source_state,
                candidate_metadata=bool(c),threshold_available=threshold is not None,selection_valid=valid,analysis_eligible=available,issues=';'.join(error)))
            if not available: continue
            lookup={str(x['claim_id']):x for x in c}; selected=[lookup[x] for x in ids]
            values=[float(x['value']) for x in selected]; unsupported=[x['benchmark_status']=='unsupported' for x in selected]
            f=sum(unsupported); score=sum(values); target=score+1e-9>=threshold
            row=dict(request_id=rid,block=block,artifact_id=r['artifact_id'],pool_id=r['pool_id'],cluster_id=cluster,
                model=r['model_name'],condition=r['prompt_condition'],target_n=r['target_n'],threshold=threshold,
                target_success=target,bad_artifact=f>0,unsupported_count=f,selected_score=score,selected_ids=ids,
                selected_values=values,selected_unsupported=unsupported,pool_value_std=float(np.std([float(x['value']) for x in c])))
            observations.append(row)
            if r['pool_id'] not in {x['pool_id'] for x in candidates if x['block']==block}:
                candidates.append(dict(block=block,pool_id=r['pool_id'],cluster_id=cluster,values=[float(x['value']) for x in c],unsupported=[x['benchmark_status']=='unsupported' for x in c],ids=[str(x['claim_id']) for x in c]))
    return observations,candidates,coverage

def replay(arg):
    row,cache=arg
    rows=cached_audit_matrix(row,cache,replays=REPLAYS,seed=SEED)
    for x in rows:
        assert 0<=x['pass_probability']<=1
        if x['budget']==0: assert abs(x['pass_probability']-1)<1e-12
        if x['budget']==row['target_n'] and row['bad_artifact']: assert abs(x['pass_probability'])<1e-12
    return rows

def bootstrap_tables(audit):
    results=[]; metrics=['Pr_B','Pr_T','Pr_P','Pr_P_given_B','Pr_B_and_P','Pr_T_B_P','Pr_T_P','Pr_B_given_P','Pr_B_given_T_P','E_f_times_pass']
    # Resample whole pools/components, retaining all condition and repeat records.
    for (block,condition),part in audit.groupby(['block','condition'],sort=True):
        clusters=sorted(part.cluster_id.unique()); ci={c:i for i,c in enumerate(clusters)}
        keys=['policy','budget','noise_type','noise_key']
        grouped=list(part.groupby(keys,sort=True,dropna=False)); nconfig=len(grouped); nc=len(clusters)
        nums=np.zeros((nc,nconfig,10)); dens=np.zeros((nc,nconfig,10)); configs=[]
        for j,(key,group) in enumerate(grouped):
            configs.append(key)
            for cluster,g in group.groupby('cluster_id'):
                t=g.target_success.to_numpy(float); b=g.bad_artifact.to_numpy(float); f=g.unsupported_count.to_numpy(float); q=g.pass_probability.to_numpy(float); ones=np.ones(len(g))
                numerator=np.array([b.sum(),t.sum(),q.sum(),(b*q).sum(),(b*q).sum(),(t*b*q).sum(),(t*q).sum(),(b*q).sum(),(t*b*q).sum(),(f*q).sum()])
                denominator=np.array([len(g),len(g),len(g),b.sum(),len(g),len(g),len(g),q.sum(),(t*q).sum(),len(g)])
                nums[ci[cluster],j]=numerator; dens[ci[cluster],j]=denominator
        rng=np.random.default_rng(SEED); weights=rng.multinomial(nc,[1/nc]*nc,size=BOOT).astype(float)
        N=weights@nums.reshape(nc,-1); D=weights@dens.reshape(nc,-1)
        ratios=np.divide(N,D,out=np.full_like(N,np.nan),where=D>0); pointn=nums.sum(axis=0).reshape(-1); pointd=dens.sum(axis=0).reshape(-1)
        point=np.divide(pointn,pointd,out=np.full_like(pointn,np.nan),where=pointd>0)
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning); bounds=np.nanquantile(ratios,[.025,.975],axis=0)
        valid=np.isfinite(ratios).sum(axis=0)
        for j,key in enumerate(configs):
            for k,metric in enumerate(metrics):
                idx=j*10+k; val=point[idx]; lo=bounds[0,idx]; hi=bounds[1,idx]
                results.append(dict(block=block,condition=condition,policy=key[0],budget=key[1],noise_type=key[2],noise=key[3],metric=metric,
                    estimate=val,ci_low=lo,ci_high=hi,clusters=nc,denominator=pointd[idx],bootstrap_defined=int(valid[idx]),bootstrap_total=BOOT))
        print('Bootstrap',block,condition,'clusters',nc,'configs',nconfig,flush=True)
    return pd.DataFrame(results)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4); args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    observations,candidates,coverage=load_data(); cv=pd.DataFrame(coverage); cv.to_csv(OUT/'coverage_observations.csv',index=False)
    cv.groupby(['block','source_state','candidate_metadata','threshold_available','selection_valid','analysis_eligible','issues'],dropna=False).size().rename('n').reset_index().to_csv(OUT/'coverage_summary.csv',index=False)
    print('Coverage',len(coverage),'eligible',len(observations),'issues',cv.issues.value_counts().to_dict(),flush=True)
    (OUT/'observations.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in observations),encoding='utf-8')
    cache=OUT/'replay_cache'; replay_start=time.monotonic(); allrows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i,(obs,rows) in enumerate(zip(observations,executor.map(replay,((x,cache) for x in observations),chunksize=2))):
            context={k:obs[k] for k in ('block','condition','cluster_id','pool_id','target_success','bad_artifact','unsupported_count')}
            for row in rows: allrows.append({**row,**context})
            if (i+1)%100==0: print('Replayed',i+1,'/',len(observations),flush=True)
    audit=pd.DataFrame(allrows);audit['noise_type']=audit.noise_type.fillna('');audit['noise_key']=audit.noise.fillna(-1.0)
    audit.to_parquet(OUT/'artifact_policy_replays.parquet',index=False); replay_seconds=time.monotonic()-replay_start
    stats_start=time.monotonic(); results=bootstrap_tables(audit); results.to_parquet(OUT/'joint_reliability.parquet',index=False)
    for name,query in [('joint_reliability',results),('inspection_budget_curves',results[results.metric.isin(['Pr_P_given_B','Pr_B_and_P','Pr_T_B_P'])]),('ranking_noise_robustness',results[(results.noise_type.isin(['normalized','raw'])) & results.metric.isin(['Pr_P_given_B','Pr_B_and_P'])])]: write_table(query,name,OUT)
    diag=[]
    for p0 in candidates:
        for b in (1,2,3,5):
            if b<=len(p0['values']):diag.append(dict(scope='candidate_pool',block=p0['block'],pool_id=p0['pool_id'],cluster_id=p0['cluster_id'],budget=b,**ranking_diagnostics(p0['values'],p0['unsupported'],b,ids=p0['ids'])))
    for o in observations:
        for b in (1,2,3,5):
            if b<=o['target_n']:diag.append(dict(scope='selected_artifact',block=o['block'],pool_id=o['pool_id'],cluster_id=o['cluster_id'],condition=o['condition'],request_id=o['request_id'],budget=b,**ranking_diagnostics(o['selected_values'],o['selected_unsupported'],b,ids=o['selected_ids'])))
    diag=pd.DataFrame(diag); write_table(diag,'contribution_support_diagnostics',OUT)
    # Paired policy contrasts: matched cluster bootstrap, never pairing across pools.
    contrasts=[]
    for (block,condition),part in audit[(audit.budget==3)&(audit.policy.isin(['uniform','value_targeted','reversed','hybrid_historical_b3']))].groupby(['block','condition']):
        from statistical_analysis import paired_contrast
        for policy in ('value_targeted','reversed','hybrid_historical_b3'):
            for metric in ('joint_bad_pass','conditional_bad_pass','target_bad_pass'):
                clusters=defaultdict(dict)
                for (cluster,pol),g in part.groupby(['cluster_id','policy']):
                    b=g.bad_artifact.to_numpy(float);t=g.target_success.to_numpy(float);q=g.pass_probability.to_numpy(float)
                    num=(b*q*(t if metric=='target_bad_pass' else 1)).sum();den=b.sum() if metric=='conditional_bad_pass' else len(g)
                    clusters[cluster][pol]=(num,den)
                res=paired_contrast(clusters,{'uniform':-1,policy:1},replicates=BOOT,sign_flips=BOOT)
                contrasts.append(dict(block=block,condition=condition,metric=metric,contrast=policy+'_minus_uniform',**res))
    contrasts=pd.DataFrame(contrasts);write_table(contrasts,'paired_policy_contrasts',OUT)
    elapsed=time.monotonic()-start
    info=dict(recorded=len(coverage),eligible=len(observations),candidates=len(candidates),replays_per_configuration=REPLAYS,bootstrap_replicates=BOOT,workers=args.workers,replay_seconds=replay_seconds,analysis_seconds=time.monotonic()-stats_start,total_seconds=elapsed,peak_rss_kib_main=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_rss_kib_children=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,no_api_calls=True)
    (OUT/'runtime.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info,indent=2),flush=True)

if __name__=='__main__':main()
