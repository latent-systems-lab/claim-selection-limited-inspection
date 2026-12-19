"""Validate and summarize the completed historical-only production analysis."""
import json, time, itertools, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from publication_exports import write_table
from audit_metrics import posterior_scenario
from historical_production import OUT, BOOT, SEED

def main():
    t0=time.monotonic();a=pd.read_parquet(OUT/'artifact_policy_replays.parquet');s=pd.read_parquet(OUT/'joint_reliability.parquet');c=pd.read_csv(OUT/'coverage_observations.csv')
    assert len(c)==1472 and c.analysis_eligible.sum()==1471
    assert c.loc[c.source_state.str.startswith('corrupt'),'candidate_metadata'].all() and c.loc[c.source_state.str.startswith('corrupt'),'threshold_available'].all()
    assert a.loc[a.number_replays.gt(0),'number_replays'].eq(10000).all()
    assert a.pass_probability.between(0,1).all()
    assert np.allclose(a[a.budget==0].pass_probability,1)
    assert (a.groupby('request_id').budget.max()>0).all()
    # Exact random inspection, including boundary budgets.
    obs={x['request_id']:x for x in map(json.loads,(OUT/'observations.jsonl').read_text().splitlines())}
    uniform=a[a.policy.eq('uniform')]
    for r in uniform.itertuples():
        n=obs[r.request_id]['target_n']; f=r.unsupported_count; b=r.budget
        q=math.comb(n-f,b)/math.comb(n,b) if b<=n-f else 0
        assert abs(r.pass_probability-q)<1e-12
    # Random ranking is an implementation control for exact uniform inspection.
    control=a[(a.policy=='random_ranking')&(a.budget==3)][['request_id','pass_probability']].merge(
        uniform[uniform.budget==3][['request_id','pass_probability']],on='request_id',suffixes=('_mc','_exact'),validate='one_to_one')
    difference=(control.pass_probability_mc-control.pass_probability_exact).mean()
    standard_error=np.sqrt((control.pass_probability_exact*(1-control.pass_probability_exact)/10000).sum())/len(control)
    assert abs(difference)<=5*standard_error+1e-12,(difference,standard_error)
    monotone=a[a.policy.isin(['uniform','value_targeted','reversed','random_ranking','noisy_value'])].sort_values('budget')
    for _,g in monotone.groupby(['request_id','policy','noise_type','noise_key'],dropna=False):
        assert (g.pass_probability.diff().dropna()<=1e-12).all()
    # Conditional and joint identities, with undefined zero denominators retained.
    index=['block','condition','policy','budget','noise_type','noise']
    w=s.pivot(index=index,columns='metric',values='estimate')
    np.testing.assert_allclose((w.Pr_B*w.Pr_P_given_B).dropna(),w.loc[(w.Pr_B*w.Pr_P_given_B).dropna().index,'Pr_B_and_P'],atol=1e-12)
    np.testing.assert_allclose((w.Pr_P*w.Pr_B_given_P).dropna(),w.loc[(w.Pr_P*w.Pr_B_given_P).dropna().index,'Pr_B_and_P'],atol=1e-12)
    np.testing.assert_allclose((w.Pr_T_P*w.Pr_B_given_T_P).dropna(),w.loc[(w.Pr_T_P*w.Pr_B_given_T_P).dropna().index,'Pr_T_B_P'],atol=1e-12)
    # Every eligible artifact: whole budget, all noise levels, 10k replays.
    for request,g in a.groupby('request_id'):
        n=obs[request]['target_n']
        for pol in ['uniform','value_targeted','reversed','random_ranking','hybrid_historical_one_core']:
            assert set(g[g.policy.eq(pol)].budget)==set(range(n+1)),(request,pol)
        for alpha in (0,.1,.25,.5,1,2,4):
            for pol in ('noisy_value','hybrid_extended'):
                assert set(g[(g.policy==pol)&(g.noise_type=='normalized')&(g.noise==alpha)].budget)==set(range(n+1))
    # Previously reported primary published reproduction rounded values.
    reference={'audit_aware_descriptive':(.9875,1.575,.358438),'goal_directed':(.98125,1.75625,.328616),'informed_neutral':(.9875,1.8875,.294375),'scaffolded':(.99375,1.575,.3575)}
    lines=[]
    for condition,(target,unsupported,q) in reference.items():
        u=uniform[(uniform.block=='feverous_primary')&(uniform.condition==condition)&(uniform.budget==3)]
        actual=(u.target_success.mean(),u.unsupported_count.mean(),(u.bad_artifact*u.pass_probability).sum()/u.bad_artifact.sum())
        assert np.allclose(actual,(target,unsupported,q),atol=1e-6),(condition,actual)
        lines.append(dict(condition=condition,target_success=actual[0],unsupported_count=actual[1],conditional_bad_pass=actual[2],joint_bad_pass=(u.bad_artifact*u.pass_probability).mean()))
    write_table(pd.DataFrame(lines),'exact_primary_reproduction_check',OUT)
    # Conditional scenarios: explicit hypothetical good prior, not empirical prevalence.
    scen=[]
    q=s[(s.policy=='uniform')&(s.budget==3)&(s.metric=='Pr_P_given_B')]
    for x in q.itertuples():
        if not np.isfinite(x.estimate):continue
        for prior in (.10,.25,.50,.75,.90):
            for loss in (1,2,3,5,10,20,50,100):
                scen.append(dict(block=x.block,condition=x.condition,budget=3,policy='uniform',hypothetical_good_prior=prior,loss_value_ratio=loss,conditional_bad_pass=x.estimate,**posterior_scenario(prior,x.estimate,loss)))
    write_table(pd.DataFrame(scen),'hypothetical_decision_scenarios',OUT)
    # Matched within-block condition contrasts, pool/component clustered, with
    # ratio numerator/denominator resampled together. No synthetic cell labels.
    rows=[]; base=uniform[uniform.budget.eq(3)].copy()
    for block,group in base.groupby('block'):
        conditions=sorted(group.condition.unique())
        for left,right in itertools.combinations(conditions,2):
            pair=group[group.condition.isin([left,right])]; cl=sorted(set(pair[pair.condition.eq(left)].cluster_id)&set(pair[pair.condition.eq(right)].cluster_id))
            if len(cl)<2:continue
            data=[]
            for cluster in cl:
                records=[]
                for condition in (left,right):
                    g=pair[(pair.cluster_id==cluster)&(pair.condition==condition)];b=g.bad_artifact.to_numpy(float);tar=g.target_success.to_numpy(float);f=g.unsupported_count.to_numpy(float);p=g.pass_probability.to_numpy(float)
                    records.append(([b.sum(),tar.sum(),p.sum(),(b*p).sum(),(b*p).sum(),(tar*b*p).sum(),f.sum()],[len(g),len(g),len(g),len(g),b.sum(),len(g),len(g)]))
                data.append(records)
            x=np.asarray(data,float);num=x[:,:,0,:];den=x[:,:,1,:];rng=np.random.default_rng(SEED);weights=rng.multinomial(len(cl),[1/len(cl)]*len(cl),BOOT)
            bn=np.einsum('bc,ckm->bkm',weights,num);bd=np.einsum('bc,ckm->bkm',weights,den)
            ratios=np.divide(bn,bd,out=np.full_like(bn,np.nan),where=bd>0);diff=ratios[:,1,:]-ratios[:,0,:]
            n=num.sum(axis=0);d=den.sum(axis=0);point=np.divide(n,d,out=np.full_like(n,np.nan),where=d>0);difference=point[1]-point[0]
            for i,metric in enumerate(['Pr_B','Pr_T','Pr_P','Pr_B_and_P','Pr_P_given_B','Pr_T_B_P','unsupported_count']):
                v=diff[:,i];v=v[np.isfinite(v)];lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
                rows.append(dict(block=block,contrast=right+'_minus_'+left,metric=metric,estimate=difference[i],ci_low=lo,ci_high=hi,matched_clusters=len(cl),valid_bootstrap_replicates=len(v),bootstrap_total=BOOT,interpretation='exploratory historical contrast; paired cluster bootstrap'))
    write_table(pd.DataFrame(rows),'historical_condition_contrasts',OUT)
    # Rank quality relates to audit effectiveness on the same artifact.
    diag=pd.read_csv(OUT/'contribution_support_diagnostics.csv'); d=diag[(diag.scope=='selected_artifact')&(diag.budget==3)]
    pivot=a[(a.budget==3)&a.policy.isin(['uniform','value_targeted'])].pivot_table(index='request_id',columns='policy',values='pass_probability')
    joined=d.join(pivot,on='request_id');joined['targeted_minus_uniform']=joined['value_targeted']-joined['uniform']
    relationship=[]
    for block,g in joined.groupby('block'):
        for metric in ('auc','point_biserial','top_unsupported','bottom_unsupported'):
            v=g[[metric,'targeted_minus_uniform']].dropna()
            relationship.append(dict(block=block,diagnostic=metric,n=len(v),spearman=v[metric].corr(v.targeted_minus_uniform,method='spearman') if len(v)>1 and v[metric].nunique()>1 and v.targeted_minus_uniform.nunique()>1 else None))
    write_table(pd.DataFrame(relationship),'ranking_effectiveness_relationship',OUT)
    # Explicit rank correlations and overlaps for each noisy artifact and budget.
    rank=a[(a.policy=='noisy_value') & (a.noise_type.isin(['normalized','raw']))][['block','condition','request_id','pool_id','budget','noise_type','noise','kendall','spearman','top_overlap','pass_probability']]
    rank.to_parquet(OUT/'ranking_noise_diagnostics.parquet',index=False)
    ranking_summary=rank.groupby(['block','condition','budget','noise_type','noise'],dropna=False)[['kendall','spearman','top_overlap','pass_probability']].mean().reset_index()
    write_table(ranking_summary,'ranking_noise_diagnostics',OUT)
    coverage=c.groupby(['block','source_state','candidate_metadata','threshold_available','selection_valid','analysis_eligible','issues'],dropna=False).size().rename('n').reset_index()
    write_table(coverage,'historical_coverage',OUT)
    runtime=json.loads((OUT/'runtime.json').read_text());runtime['validation_seconds']=time.monotonic()-t0;runtime['total_with_validation_seconds']=runtime['total_seconds']+runtime['validation_seconds'];(OUT/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
    total=len(c); eligible=int(c.analysis_eligible.sum()); valid=int(c.selection_valid.sum())
    (OUT/'VALIDATION.md').write_text(f'# Historical production validation\n\n{total} recorded observations; {valid} with valid selections; {eligible} eligible for analysis. Exact uniform pass probabilities, probability decompositions and the full budget/policy/noise grid were checked numerically; stochastic estimates use a fixed seed with 10,000 replays and 10,000 paired cluster-bootstrap resamples.\n',encoding='utf-8')
    print('Validated identities, complete budgets/noise grid and historical reference. Runtime',runtime,flush=True)
if __name__=='__main__':main()
