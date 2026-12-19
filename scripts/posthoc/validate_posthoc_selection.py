"""Independent numerical checks of actual post-hoc outputs, without new inference."""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[2]
data=root/'study'
out=root/'results/reproduced/posthoc'
a=pd.read_parquet(data/'outputs/live/normalized/artifacts.parquet')
a=a[a.valid_output.eq(True)].copy()
mapping=pd.read_csv(data/'outputs/methodology_validation/dependency_clusters.csv').set_index('pool_id').source_component.to_dict()
a['q']=[math.comb(6-int(f),3)/20 if f<=3 else 0 for f in a.unsupported_count]
a['bp']=a.bad_artifact.astype(float)*a.q
checks=[]
direct=pd.read_csv(out/'risk_minus_audit.csv')
for (model,regime),b in a[a.model_id.ne('gpt-5.4')].groupby(['model_id','target_regime']):
    for metric in ['unsupported_count','supported_only_success','mg_exact','q_bad']:
        temp=b.copy()
        temp['num']=temp.bp if metric=='q_bad' else temp[metric].astype(float).fillna(0)
        temp['den']=temp.bad_artifact.astype(float) if metric=='q_bad' else temp.target_success.astype(float) if metric=='mg_exact' else 1.
        p=temp.groupby(['pool_id','condition_id'])[['num','den']].mean().unstack().reindex(columns=pd.MultiIndex.from_product([['num','den'],['audit_only','risk_only']]))
        for unit in ['pool','source_component']:
            if unit=='source_component':p2=p.groupby(p.index.map(mapping)).sum().sort_index()
            else:p2=p.sort_index()
            pairs=np.stack([p2['num'].values,p2['den'].values],axis=-1)
            ids=np.random.default_rng(20261207).integers(len(pairs),size=(10000,len(pairs)))
            sums=pairs[ids].sum(axis=1)
            values=np.divide(sums[:,:,0],sums[:,:,1],out=np.full(sums.shape[:2],np.nan),where=sums[:,:,1]>0)
            diff=values[:,1]-values[:,0];lo,hi=np.nanquantile(diff,[.025,.975])
            r=direct[direct.model_id.eq(model)&direct.target_regime.eq(regime)&direct.metric.eq(metric)&direct.cluster_unit.eq(unit)].iloc[0]
            error=max(abs(lo-r.ci_low),abs(hi-r.ci_high))
            assert error<1e-10,(model,regime,metric,unit,error)
            checks.append(dict(model=model,regime=regime,metric=metric,unit=unit,ci_max_error=error))
# Independently check all 12 component omissions on the headline outcomes.
loco=pd.read_csv(out/'leave_one_component_out.csv')
for r in loco[loco.metric.isin(['unsupported_count','supported_only_success'])].itertuples():
    b=a[a.model_id.eq(r.model_id)&a.target_regime.eq(r.target_regime)]
    b=b[b.pool_id.map(mapping).ne(r.omitted_component)]
    means=b.groupby(['pool_id','condition_id'])[r.metric].mean().unstack().mean()
    if r.contrast=='risk_minus_audit':actual=means.risk_only-means.audit_only
    elif r.contrast=='combined':actual=means.combined-means.goal_baseline
    elif r.contrast=='risk_main':actual=.5*((means.risk_only-means.goal_baseline)+(means.combined-means.audit_only))
    elif r.contrast=='audit_main':actual=.5*((means.audit_only-means.goal_baseline)+(means.combined-means.risk_only))
    else:actual=means.combined-means.risk_only-means.audit_only+means.goal_baseline
    assert abs(actual-r.omitted_estimate)<1e-10
pd.DataFrame(checks).to_csv(out/'independent_direct_bootstrap_checks.csv',index=False)
result=dict(independent_direct_ci_rows=len(checks),maximum_ci_error=max(r['ci_max_error'] for r in checks),
            independently_checked_headline_omissions=int(loco.metric.isin(['unsupported_count','supported_only_success']).sum()),
            api_requests=0,all_checks_passed=True)
(out/'independent_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
