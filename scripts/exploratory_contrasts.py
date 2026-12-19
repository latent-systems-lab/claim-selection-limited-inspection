"""Export-level arithmetic checks and exploratory paired joint-reliability contrasts.
Uses only exports from earlier workflow stages: no API calls and no raw-output revalidation.
Resampling keeps the original equal-pool weights.
"""
from pathlib import Path
import pandas as pd, numpy as np, math, json
root=Path(__import__('os').environ.get('EXPLORATORY_ROOT', Path(__file__).resolve().parents[1] / 'results/reproduced/exploratory'))
inputs=root/'inputs'
t=a=new=inputs
r=pd.read_csv(inputs/'ranking_diagnostics.csv'); w=pd.read_csv(a/'wording_quality_flags.csv'); deps=pd.read_csv(a/'dependency_clusters.csv')
assert w.request_id.nunique()==len(w)==2720 and w.valid_output.sum()==2717
r=r[r.scope=='selected_artifact'].merge(w,on='request_id',validate='one_to_one').merge(deps[['pool_id','source_component']],on='pool_id',validate='many_to_one')
assert len(r)==2717 and r.valid_output.all() and r.n.eq(6).all()
assert set(r.request_id)==set(w[w.valid_output].request_id)
r['bad']=(r.n_unsupported>0).astype(float)
feas=pd.read_csv(t/'table_pool_feasibility.csv'); assert len(feas)==40 and feas.eligible.all() and feas.original_f_star.ge(1).all() and feas.supported_f_star.eq(0).all()
r=r.merge(feas[['pool_id','original_threshold','supported_threshold','original_f_star','supported_f_star']],on='pool_id',validate='many_to_one')
r['value_sum']=(r.n-r.n_unsupported)*r.mean_supported.fillna(0)+r.n_unsupported*r.mean_unsupported.fillna(0)
# Values in this study have integer scale; the exported group means retain enough precision.
assert np.max(np.abs(r.value_sum-r.value_sum.round()))<1e-10
r['threshold']=np.where(r.target_regime=='original',r.original_threshold,r.supported_threshold)
r['f_star']=np.where(r.target_regime=='original',r.original_f_star,r.supported_f_star)
r['target_success']=(r.value_sum>=r.threshold-1e-10).astype(float)
r['mg_num']=(r.n_unsupported-r.f_star)*r.target_success
assert r.mg_num.ge(0).all()
r['supported_only_success']=r.target_success*(1-r.bad)
r['near_minimal_success']=r.target_success*(r.n_unsupported-r.f_star<=1)
r['exact_minimal_success']=r.target_success*(r.n_unsupported-r.f_star==0)

keys=['model_id','target_regime','condition_id']; gkeys=keys+['pool_id']
cell=pd.read_csv(t/'table_factorial_cell_results.csv').set_index(keys)
calc=r.groupby(gkeys)[['n_unsupported','bad']].mean().groupby(keys).mean()
err=float(np.max(np.abs(calc.to_numpy()-cell.loc[calc.index,['unsupported_count','bad_artifact']].to_numpy())))
assert err<1e-12
metrics=['target_success','supported_only_success','near_minimal_success','exact_minimal_success','mg_num']
ct=r.groupby(gkeys)[metrics].mean().groupby(keys).mean(); ct['mg_exact_pooled_success_ratio']=ct.mg_num/ct.target_success
cols=metrics[:-1]+['mg_exact_pooled_success_ratio']; err_full=float(np.max(np.abs(ct[cols].to_numpy()-cell.loc[ct.index,cols].to_numpy()))); assert err_full<1e-12

j=pd.read_csv(t/'table_joint_audit_outcomes.csv'); uniform=j[j.policy=='uniform'].set_index(keys+['budget'])
max_err=0
for b in range(7):
 r['q']= [math.comb(6-int(f),b)/math.comb(6,b) if 6-int(f)>=b else 0 for f in r.n_unsupported]
 r['bad_pass']=r.bad*r.q; r['f_pass']=r.n_unsupported*r.q; r['target_bad_pass']=r.target_success*r.bad_pass; r['target_pass']=r.target_success*r.q
 c=r.groupby(gkeys)[['bad','q','bad_pass','f_pass','target_bad_pass','target_pass']].mean().groupby(keys).mean()
 target=uniform.xs(b,level='budget').loc[c.index]
 max_err=max(max_err,float(np.abs(c.to_numpy()-target[['Pr_B','Pr_P','Pr_B_and_P','E_f_times_pass','Pr_T_B_P','Pr_T_P']].to_numpy()).max()),float(np.abs(c.bad_pass/c.bad-target.Pr_P_given_B).max()))
assert max_err<1e-12
# b=3, additional post-hoc combined-minus-goal contrasts from per-artifact n/f.
b=3;r['q']=[math.comb(6-int(f),b)/math.comb(6,b) if 6-int(f)>=b else 0 for f in r.n_unsupported];r['bad_pass']=r.bad*r.q;r['target_bad_pass']=r.target_success*r.bad_pass
rngseed=20261205; rows=[]
for (m,reg),block in r.groupby(keys[:2]):
 block=block[block.condition_id.isin(['goal_baseline','combined'])]
 for metric in ['Pr_B','Pr_P_given_B','Pr_B_and_P','Pr_T_B_P']:
  x=block.groupby(['pool_id','source_component','condition_id'])[['bad','bad_pass','target_bad_pass']].mean().reset_index()
  x['num']=x.bad if metric=='Pr_B' else (x.target_bad_pass if metric=='Pr_T_B_P' else x.bad_pass); x['den']=x.bad if metric=='Pr_P_given_B' else 1.
  pools=x.pivot(index=['pool_id','source_component'],columns='condition_id',values=['num','den']).dropna()
  assert len(pools)==(20 if m=='gpt-5.4' else 40)
  for unit in ['pool','source_component']:
   z=pools if unit=='pool' else pools.groupby(level='source_component').sum()
   arr=z.loc[:,[('num','goal_baseline'),('den','goal_baseline'),('num','combined'),('den','combined')]].to_numpy()
   point=arr.sum(axis=0); est=point[2]/point[3]-point[0]/point[1]
   rng=np.random.default_rng(rngseed); draws=arr[rng.integers(len(arr),size=(10000,len(arr)))].sum(axis=1)
   valid=(draws[:,1]>0)&(draws[:,3]>0); draws=draws[valid]; d=draws[:,2]/draws[:,3]-draws[:,0]/draws[:,1]; lo,hi=np.quantile(d,[.025,.975])
   rows.append(dict(model_id=m,target_regime=reg,metric=metric,cluster_unit=unit,clusters=len(arr),estimate=est,ci_low=lo,ci_high=hi,valid_replicates=len(d)))
pd.DataFrame(rows).to_csv(root/'exploratory_joint_contrasts.csv',index=False)
# Wording flags are not semantic judgments; sensitivity restricting to unchanged texts is post-treatment and descriptive.
rows=[]
for k,block in r.groupby(keys):
 for scope,bb in [('all_valid',block),('no_control_characters',block[block.generated_text_contains_control_character.astype(str).str.lower()!='true']),('whitespace_normalized_match_only',block[block.wording_differs_after_whitespace_normalization.astype(str).str.lower()!='true'])]:
  g=bb.groupby('pool_id')[['n_unsupported','bad','bad_pass','supported_only_success','target_success']].mean().mean(); rows.append(dict(zip(keys,k),scope=scope,artifacts=len(bb),pools=bb.pool_id.nunique(),unsupported=g.n_unsupported,Pr_B=g.bad,supported_only_success=g.supported_only_success,target_success=g.target_success,Pr_B_and_P=g.bad_pass,Pr_P_given_B=g.bad_pass/g.bad if g.bad else np.nan))
pd.DataFrame(rows).to_csv(root/'wording_restriction_sensitivity.csv',index=False)
# Check factorial additive contrasts, and the independence of cell vs conditional MG definition.
s=pd.read_csv(inputs/'statistical_results.csv'); coeff={'audit_main':[-.5,.5,-.5,.5],'risk_main':[-.5,-.5,.5,.5],'interaction':[1,-1,-1,1],'combined':[-1,0,0,1]}; order=['goal_baseline','audit_only','risk_only','combined']
max_factor=0; checked=0
for (m,reg),d in cell.reset_index().groupby(keys[:2]):
 d=d.set_index('condition_id'); ss=s[(s.model_id==m)&(s.target_regime==reg)]
 for metric in ['unsupported_count','target_success','near_minimal_success','supported_only_success','bad_artifact','mg_exact']:
  col='mg_exact_pooled_success_ratio' if metric=='mg_exact' else metric
  for contrast,c in coeff.items():
   if len(d)==2 and contrast!='combined':continue
   val=d.loc['combined',col]-d.loc['goal_baseline',col] if len(d)==2 else float(d.loc[order,col]@c)
   v=ss[(ss.metric==metric)&(ss.contrast==contrast)]
   if len(v)==1:
    max_factor=max(max_factor,abs(val-v.estimate.iloc[0]));checked+=1
assert max_factor<1e-12
summary={'unique_request_ids':len(w),'valid_ids':len(r),'invalid_ids':int((~w.valid_output).sum()),'checked_uniform_artifact_budget_pairs':len(r)*7,'max_error_composition_cells':err,'max_error_reconstructed_attainment_and_mg':err_full,'max_error_uniform_cells':max_err,'factorial_contrasts_checked_from_cell_means':checked,'max_error_factorial_contrasts':max_factor,'source_components':int(deps.source_component.nunique()),'raw_records_available':False,'scope':'Export-level arithmetic plus exploratory paired contrasts; no independent raw-output or semantic validation.'}
(root/'export_arithmetic_audit.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2)); print(pd.read_csv(root/'exploratory_joint_contrasts.csv').query("metric=='Pr_B_and_P'").round(5).to_string(index=False))
