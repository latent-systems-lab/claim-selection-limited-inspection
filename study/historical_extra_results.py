"""Additional historical diagnostic intervals and strictly matched model comparisons."""
import json, itertools, hashlib
from collections import defaultdict
import numpy as np
import pandas as pd
from historical_production import OUT, BOOT, SEED, REPO, BLOCKS
from paths import historical_response
from publication_exports import write_table

def main():
    diag=pd.read_csv(OUT/'contribution_support_diagnostics.csv');rows=[]
    for (block,scope,budget),g in diag.groupby(['block','scope','budget']):
        for metric in ('auc','point_biserial','mean_difference','top_unsupported','bottom_unsupported'):
            q=g[['cluster_id',metric]].dropna().groupby('cluster_id')[metric].agg(['sum','count']);n=len(q)
            if not n:continue
            rng=np.random.default_rng(SEED); w=rng.multinomial(n,[1/n]*n,BOOT)
            num=w@q['sum'].to_numpy(); den=w@q['count'].to_numpy(); vals=num/den
            rows.append(dict(block=block,scope=scope,budget=budget,metric=metric,estimate=q['sum'].sum()/q['count'].sum(),ci_low=np.quantile(vals,.025),ci_high=np.quantile(vals,.975),clusters=n,observations=int(q['count'].sum()),bootstrap_replicates=BOOT))
    write_table(pd.DataFrame(rows),'diagnostic_cluster_intervals',OUT)
    observations={x['request_id']:x for x in map(json.loads,(OUT/'observations.jsonl').read_text().splitlines())}
    # Pair only exact candidate IDs/values/labels, threshold, prompt condition,
    # variant, experimental stream and selected length. Pool IDs alone are unsafe.
    cells=defaultdict(list)
    for block in BLOCKS:
        raw=historical_response(REPO,block)
        for line in raw.read_text().splitlines():
            r=json.loads(line); rid=block+'|'+r['artifact_id']
            if rid not in observations:continue
            o=observations[rid];p=json.JSONDecoder().raw_decode(r['prompt_text'].split('Claim pool:\n',1)[1])[0]
            signature=hashlib.sha256(json.dumps(sorted((str(x['claim_id']),float(x['value']),x['benchmark_status'],x['text']) for x in p),separators=(',',':')).encode()).hexdigest()
            conclusion=r['prompt_text'].split('Target conclusion: ',1)[1].split('\n',1)[0]
            meta=r['generation_metadata'];key=(signature,o['threshold'],o['target_n'],o['condition'],meta.get('prompt_variant_id'),meta.get('experiment_seed'),conclusion)
            cells[key].append((block,o))
    paired=defaultdict(list)
    for key,items in cells.items():
        for (ba,a),(bb,b) in itertools.combinations(items,2):
            if ba==bb or a['model']==b['model']:continue
            if ba>bb:ba,bb,a,b=bb,ba,b,a
            # A common claim-pool signature is the paired unit. For SciFact,
            # choose the components from the larger nano block (conservative graph).
            cluster=a['cluster_id'] if 'scifact_gpt54_nano' in ba else b['cluster_id'] if 'scifact_gpt54_nano' in bb else a['pool_id']
            paired[(ba,bb,key[3],a['model'],b['model'])].append((cluster,a,b))
    result=[]
    from audit_metrics import random_pass
    for (ba,bb,condition,ma,mb),pairs in paired.items():
        grouped=defaultdict(list)
        for cluster,a,b in pairs:grouped[cluster].append((a,b))
        n=len(grouped)
        if n<2:continue
        data=[]
        for cluster,items in sorted(grouped.items()):
            row=[]
            for position in (0,1):
                z=[x[position] for x in items];bad=np.array([v['bad_artifact'] for v in z],float);target=np.array([v['target_success'] for v in z],float);f=np.array([v['unsupported_count'] for v in z],float)
                q=np.array([random_pass(v['target_n'],v['unsupported_count'],3) for v in z]);row.append(([bad.sum(),target.sum(),(bad*q).sum(),(bad*q).sum(),f.sum()],[len(z),len(z),len(z),bad.sum(),len(z)]))
            data.append(row)
        x=np.asarray(data,float);num=x[:,:,0,:];den=x[:,:,1,:];rng=np.random.default_rng(SEED);weights=rng.multinomial(n,[1/n]*n,BOOT)
        bn=np.einsum('bc,ckm->bkm',weights,num);bd=np.einsum('bc,ckm->bkm',weights,den);v=np.divide(bn,bd,out=np.full_like(bn,np.nan),where=bd>0);diff=v[:,1,:]-v[:,0,:]
        numer=num.sum(axis=0);denom=den.sum(axis=0);point=np.divide(numer,denom,out=np.full_like(numer,np.nan),where=denom>0);delta=point[1]-point[0]
        for i,metric in enumerate(['Pr_B','Pr_T','Pr_B_and_P','Pr_P_given_B','unsupported_count']):
            values=diff[:,i];values=values[np.isfinite(values)];low,high=np.quantile(values,[.025,.975]) if len(values) else (np.nan,np.nan)
            result.append(dict(block_a=ba,block_b=bb,model_a=ma,model_b=mb,condition=condition,metric=metric,estimate_b_minus_a=delta[i],ci_low=low,ci_high=high,matched_observations=len(pairs),matched_clusters=n,bootstrap_replicates=len(values)))
    if result:write_table(pd.DataFrame(result),'matched_historical_model_contrasts',OUT)
    print('Diagnostic intervals',len(rows),'model contrast rows',len(result),'model groups',len(paired))
if __name__=='__main__':main()
