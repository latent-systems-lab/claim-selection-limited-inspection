"""Publication exports from normalized completed batches (never fabricates data)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['svg.fonttype'] = 'none'

from study_common import ROOT


TABLES=('table_experiment_manifest','table_pool_feasibility','table_output_validity',
        'table_factorial_cell_results','table_factorial_effects','table_supported_only_results',
        'table_joint_audit_outcomes','table_inspection_policy_comparison','table_ranking_diagnostics',
        'table_model_replication','table_historical_reproduction','table_token_usage')


def md_table(df):
    # Avoid optional tabulate dependency; escape pipes in cell values.
    cols=list(df.columns)
    if not cols: return '_No columns._\n'
    fmt=lambda x: '' if pd.isna(x) else (f'{x:.4g}' if isinstance(x,(float,np.floating)) else str(x).replace('|',r'\|').replace('\n',' '))
    lines=['| '+' | '.join(map(str,cols))+' |','| '+' | '.join('---' for _ in cols)+' |']
    lines += ['| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)]
    return '\n'.join(lines)+'\n'


def write_table(frame,name,out):
    frame=frame.copy(); frame.to_csv(out/(name+'.csv'),index=False)
    (out/(name+'.md')).write_text(md_table(frame),encoding='utf-8')
    import re
    def esc(x):
        if pd.isna(x): return '--'
        s=f'{x:.4g}' if isinstance(x,(float,np.floating)) else str(x)
        mapping={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_',
                 '{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
        return re.sub(r'[\\&%$#_{}~^]',lambda m:mapping[m.group()],s)
    lines=[r'\begin{tabular}{'+'l'*len(frame.columns)+'}',r'\hline',
           ' & '.join(esc(c) for c in frame.columns)+r' \\',r'\hline']
    lines.extend(' & '.join(esc(x) for x in row)+r' \\' for row in frame.itertuples(index=False,name=None))
    lines += [r'\hline',r'\end{tabular}']
    (out/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf-8')


def _figure(out,name,title,frame,x,y,group=None,ylabel=None):
    fig,ax=plt.subplots(figsize=(7.2,4.2),layout='constrained')
    data=frame.copy()
    data=data.dropna(subset=[x,y]) if x in data and y in data else pd.DataFrame()
    if data.empty:
        ax.text(.5,.5,'No eligible observations',ha='center',va='center',transform=ax.transAxes)
    else:
        groups=data.groupby(group,dropna=False) if group and group in data else [('All',data)]
        for label,g in groups:
            g=g.sort_values(x) if pd.api.types.is_numeric_dtype(g[x]) else g
            numeric_x=pd.api.types.is_numeric_dtype(g[x])
            ax.plot(g[x].astype(float) if numeric_x else g[x].astype(str),g[y].astype(float),marker='o',label=str(label),linewidth=1.2)
        if group and data[group].nunique(dropna=False)<=12: ax.legend(fontsize=7)
        if not pd.api.types.is_numeric_dtype(data[x]): ax.tick_params(axis='x',rotation=35,labelsize=7)
    ax.set(title=title,xlabel=x.replace('_',' '),ylabel=ylabel or y.replace('_',' ')); ax.grid(alpha=.2)
    fig.savefig(out/(name+'.png'),dpi=180); fig.savefig(out/(name+'.pdf')); fig.savefig(out/(name+'.svg')); plt.close(fig)


def _panels(out,name,title,panels,ncols=2,synthetic=False):
    nrows=int(np.ceil(len(panels)/ncols))
    fig,axes=plt.subplots(nrows,ncols,figsize=(11,3.8*nrows),squeeze=False,layout='constrained')
    fig.suptitle(('SYNTHETIC TEST — ' if synthetic else '')+title)
    for ax,(frame,x,y,group,label) in zip(axes.flat,panels):
        if frame.empty or x not in frame or y not in frame:
            ax.text(.5,.5,'No eligible observations',ha='center',transform=ax.transAxes);ax.set_title(label);continue
        data=frame.dropna(subset=[x,y])
        if data.empty:
            ax.text(.5,.5,'Undefined',ha='center',transform=ax.transAxes);ax.set_title(label);continue
        groups=data.groupby(group,dropna=False) if group and group in data else [('All',data)]
        for key,g in groups:
            if pd.api.types.is_numeric_dtype(g[x]): g=g.sort_values(x);xx=g[x].astype(float)
            else: xx=g[x].astype(str)
            ax.plot(xx,g[y].astype(float),marker='o',label=str(key),linewidth=1)
            if {'ci_low','ci_high'}.issubset(g.columns) and y=='estimate':
                for xx1,(_,r) in zip(xx,g.iterrows()):
                    if pd.notna(r.ci_low) and pd.notna(r.ci_high):ax.vlines(xx1,r.ci_low,r.ci_high,linewidth=1)
        ax.set_title(label);ax.set_xlabel(x.replace('_',' '));ax.set_ylabel(y.replace('_',' '));ax.grid(alpha=.2)
        if not pd.api.types.is_numeric_dtype(data[x]):ax.tick_params(axis='x',rotation=35,labelsize=7)
        if group: ax.legend(fontsize=5 if data[group].nunique(dropna=False)>8 else 6,loc='best',ncol=2 if data[group].nunique(dropna=False)>8 else 1)
    for ax in list(axes.flat)[len(panels):]:ax.axis('off')
    fig.savefig(out/(name+'.png'),dpi=180);fig.savefig(out/(name+'.pdf'));fig.savefig(out/(name+'.svg'));plt.close(fig)


def _association_figure(out,ranking,artifacts,synthetic=False):
    from study_common import SOURCE,load_pools
    pools=load_pools(SOURCE)
    candidate={False:[],True:[]}; selected={False:[],True:[]}
    for pool in pools:
        for claim in pool.claims: candidate[not claim.is_supported].append(claim.value)
    for r in artifacts.itertuples():
        for value,bad in zip(r.selected_values,r.selected_unsupported): selected[bool(bad)].append(value)
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    fig.suptitle(('SYNTHETIC TEST — ' if synthetic else '')+'Assigned contribution and support association')
    for ax,source,title in [(axes[0,0],candidate,'Candidate-pool values'),(axes[0,1],selected,'Selected-artifact values')]:
        for bad,label in [(False,'Supported'),(True,'Unsupported')]:
            if source[bad]:ax.hist(source[bad],bins=np.arange(.5,4.6,1),density=True,alpha=.55,label=label)
        ax.set(title=title,xlabel='Assigned contribution value',ylabel='Relative frequency');ax.legend()
    rank=ranking.groupby(['pool_id','scope'],dropna=False)[['auc','point_biserial']].mean().reset_index()
    for ax,metric,title in [(axes[1,0],'auc','AUC by pool'),(axes[1,1],'point_biserial','Point-biserial correlation by pool')]:
        for scope,g in rank.groupby('scope'):
            values=g[metric].dropna()
            if len(values):ax.hist(values,bins=np.linspace(-1 if metric=='point_biserial' else 0,1,16),alpha=.55,label=scope)
        ax.set(title=title,xlabel=metric.replace('_',' '),ylabel='Number of eligible pools');ax.legend(fontsize=7)
    fig.savefig(out/'figure_F_association.png',dpi=180);fig.savefig(out/'figure_F_association.pdf');fig.savefig(out/'figure_F_association.svg');plt.close(fig)


def export(artifact_path,audit_path,stats_path,ranking_path,out,*,allow_incomplete=False):
    artifacts=pd.read_parquet(artifact_path)
    scope='synthetic' if set(artifacts.batch_id)=={'synthetic'} else 'research'
    if not allow_incomplete and not artifacts.observation_status.isin(['valid_output','invalid_output']).all():
        raise ValueError('Batch incomplete: publication export refused')
    manifest_path=Path(audit_path).parent/'analysis_manifest.json'
    if scope=='research':
        if not manifest_path.exists() or not json.loads(manifest_path.read_text())['publication_ready']:
            raise ValueError('Production replay/bootstrap not complete: publication export refused')
    audit=pd.read_parquet(audit_path) if Path(audit_path).exists() else pd.DataFrame()
    stats=pd.read_csv(stats_path) if Path(stats_path).exists() else pd.DataFrame()
    ranking=pd.read_csv(ranking_path) if Path(ranking_path).exists() else pd.DataFrame()
    if audit.empty or stats.empty or ranking.empty:
        raise ValueError('Required replay, statistical and ranking analysis outputs must exist and contain records')
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    group=['model_id','target_regime','condition_id']
    valid=artifacts[artifacts.valid_output.eq(True)].copy()
    if valid.empty: raise ValueError('No valid outputs')
    validity=(artifacts.groupby(group+['observation_status'],dropna=False).size().rename('n').reset_index())
    counts=artifacts.groupby(['model_id','study_id','target_regime'],dropna=False).size().rename('planned').reset_index()
    outcomes=['unsupported_count','unsupported_fraction','bad_artifact','target_success','mg_exact',
              'near_minimal_success','exact_minimal_success','supported_only_success']
    pool_means=valid.groupby(group+['pool_id'],dropna=False)[outcomes].mean().reset_index()
    cell=pool_means.groupby(group,dropna=False)[outcomes].mean().reset_index()
    # For MG this is explicitly a mean of pool ratios.  Keep pooled-success
    # ratio separately; these two estimands need not coincide.
    # Equal weight to pools before taking the conditional success ratio.
    mg=valid[group+['pool_id','mg_exact','target_success']].copy()
    mg['mg_numerator']=mg.mg_exact.fillna(0)
    mg['success_denominator']=mg.target_success.astype(float)
    mg=mg.groupby(group+['pool_id'],dropna=False)[['mg_numerator','success_denominator']].mean().reset_index()
    mg=mg.groupby(group,dropna=False)[['mg_numerator','success_denominator']].sum().reset_index()
    mg['mg_exact_pooled_success_ratio']=mg.mg_numerator.div(mg.success_denominator.where(mg.success_denominator!=0))
    cell=cell.merge(mg[group+['mg_exact_pooled_success_ratio']],on=group)
    attempted=artifacts[artifacts.observation_status.isin(['valid_output','invalid_output'])].copy()
    joint=['target_success','near_minimal_success','exact_minimal_success','supported_only_success']
    for metric in joint: attempted[metric]=attempted[metric].fillna(False).astype(float)
    sensitivity=attempted.groupby(group+['pool_id'],dropna=False)[joint].mean().reset_index().groupby(group,dropna=False)[joint].mean().reset_index()
    sensitivity=sensitivity.rename(columns={m:m+'_invalid_as_failure' for m in joint})
    cell=cell.merge(sensitivity,on=group,how='left')
    usagecols=['input_tokens','cached_input_tokens','output_tokens','reasoning_tokens','total_tokens']
    usage=artifacts.groupby('model_id',dropna=False)[usagecols].agg(['count','mean','sum'])
    usage.columns=['_'.join(x) for x in usage.columns]; usage=usage.reset_index()
    audit_group=[c for c in ['model_id','target_regime','condition_id','policy','budget','noise_type','noise'] if c in audit]
    if {'bad_artifact','target_success','unsupported_count'}.issubset(audit.columns):
        a=audit.copy(); a['bpass']=a.bad_artifact*a.pass_probability; a['tbpass']=a.target_success*a.bpass
        a['tpass']=a.target_success*a.pass_probability; a['fpass']=a.unsupported_count*a.pass_probability
        # Equal pool weighting after averaging repeated variants/streams.
        per_pool=a.groupby(audit_group+['pool_id'],dropna=False)[['bad_artifact','target_success','pass_probability','bpass','tbpass','tpass','fpass']].mean().reset_index()
        agg=per_pool.groupby(audit_group,dropna=False).agg(Pr_B=('bad_artifact','mean'),Pr_T=('target_success','mean'),
            Pr_P=('pass_probability','mean'),Pr_B_and_P=('bpass','mean'),Pr_T_B_P=('tbpass','mean'),
            Pr_T_P=('tpass','mean'),E_f_times_pass=('fpass','mean')).reset_index()
        for outcol,num,den in [('Pr_P_given_B','Pr_B_and_P','Pr_B'),('Pr_B_given_P','Pr_B_and_P','Pr_P'),('Pr_B_given_T_P','Pr_T_B_P','Pr_T_P')]:
            agg[outcol]=agg[num].div(agg[den].where(agg[den]!=0))
    else: raise ValueError('Replay must include target_success, bad_artifact and unsupported_count')
    feas=pd.read_csv(ROOT.parent/'results/reference/pool_feasibility.csv')
    hist=ROOT.parent/'results/reproduced/historical_reproduction.md'
    historic_path=ROOT.parent/'results/reproduced/study_run/outputs/historical/table_historical_reproduction.csv'
    historic=pd.read_csv(historic_path) if historic_path.exists() else pd.DataFrame([{'status':'unavailable','report':str(hist)}])
    outputs={'table_experiment_manifest':counts,'table_pool_feasibility':feas,'table_output_validity':validity,
             'table_factorial_cell_results':cell,'table_factorial_effects':stats,
             'table_supported_only_results':cell[cell.target_regime.eq('supported_feasible')],
             'table_joint_audit_outcomes':agg,'table_inspection_policy_comparison':agg,
             'table_ranking_diagnostics':ranking,'table_model_replication':stats,
             'table_historical_reproduction':historic,'table_token_usage':usage}
    for name in TABLES: write_table(outputs[name],name,out)
    primary=stats[(stats.target_regime=='original')&stats.contrast.str.startswith('cell_',na=False)].copy() if {'contrast','target_regime'}.issubset(stats) else pd.DataFrame()
    if not primary.empty: primary['condition_id']=primary.contrast.str.removeprefix('cell_')
    fig_a=[(primary[primary.metric==m] if 'metric' in primary else primary,'condition_id','estimate','model_id',label+' — 95% CI') for m,label in [('unsupported_count','Unsupported count'),
        ('mg_exact','Conditional exact minimality gap'),('target_success','Target success'),('near_minimal_success','Joint near-minimal success')]]
    effect=stats[(stats.target_regime=='original')&stats.contrast.isin(['audit_main','risk_main','interaction'])] if {'contrast','target_regime'}.issubset(stats) else pd.DataFrame()
    fig_a += [(effect[effect.metric==m] if 'metric' in effect else effect,'contrast','estimate','model_id',label+' — factorial contrasts with 95% CI') for m,label in [('unsupported_count','Unsupported count'),('mg_exact','Conditional MG'),('target_success','Target success'),('near_minimal_success','Near-minimal success')]]
    _panels(out,'figure_A_factorial','Factorial cells and effects',fig_a,synthetic=scope=='synthetic')
    # Explicit model/condition facets prevent pooling primary and replications.
    cell_plot=cell.copy(); cell_plot['series']=cell_plot.model_id+' / '+cell_plot.condition_id
    _panels(out,'figure_B_feasibility','Target regimes',[(cell_plot,'target_regime',m,'series',label) for m,label in [('unsupported_count','Unsupported count'),('target_success','Target success'),('supported_only_success','Supported-only target success'),('bad_artifact','Bad-artifact prevalence')]],synthetic=scope=='synthetic')
    base=agg[(agg.budget==3)&(agg.policy=='uniform')].copy()
    base['series']=base.model_id+' / '+base.target_regime
    _panels(out,'figure_C_joint_reliability','Uniform audit decomposition at b=3',[(base,'condition_id',m,'series',label) for m,label in [('Pr_B','Bad-artifact prevalence'),('Pr_P_given_B','Conditional escape'),('Pr_B_and_P','Joint bad-pass'),('Pr_T_B_P','Target-successful bad-pass')]],synthetic=scope=='synthetic')
    curves=agg[(agg.model_id=='gpt-5.4-nano')&(agg.target_regime=='original')&
      (agg.condition_id.isin(['goal_baseline','combined']))&((agg.noise_type=='')|((agg.noise_type=='raw')&(agg.noise==.25)))].copy()
    curves['series']=curves.policy+' / '+curves.condition_id
    _panels(out,'figure_D_budget','Primary model: inspection budget curves',[(curves,'budget','Pr_P_given_B','series','Conditional escape'),(curves,'budget','Pr_B_and_P','series','Joint bad-pass')],synthetic=scope=='synthetic')
    # Fix one inspection budget and condition; averaging over budgets obscures
    # the effect of ranking noise and changes the scientific estimand.
    noisy=audit[(audit.noise_type=='normalized')&(audit.budget==3)&(audit.model_id=='gpt-5.4-nano')&
                (audit.target_regime=='original')&(audit.condition_id=='combined')].copy()
    noisy['bpass']=noisy.bad_artifact*noisy.pass_probability
    noisy=noisy.groupby(['pool_id','policy','noise'],dropna=False)[['bpass','kendall','spearman','top_overlap']].mean().reset_index()
    noisy=noisy.groupby(['policy','noise'],dropna=False)[['bpass','kendall','spearman','top_overlap']].mean().reset_index()
    _panels(out,'figure_E_ranking','Primary model, combined condition, b=3',[(noisy,'noise','bpass','policy','Joint bad-pass vs noise'),(noisy,'noise','kendall','policy','Kendall rank correlation'),(noisy,'noise','spearman','policy','Spearman rank correlation'),(noisy,'noise','top_overlap','policy','Top-b overlap'),(noisy,'kendall','bpass','policy','Bad-pass vs Kendall correlation'),(noisy,'top_overlap','bpass','policy','Bad-pass vs top-b overlap')],synthetic=scope=='synthetic')
    _association_figure(out,ranking,valid,synthetic=scope=='synthetic')
    models=stats[(stats.contrast=='combined')&(stats.target_regime.isin(['original','supported_feasible']))] if {'contrast','target_regime'}.issubset(stats) else pd.DataFrame()
    _panels(out,'figure_G_models','Model-specific combined versus goal contrasts',[(models[models.metric==m] if 'metric' in models else models,'model_id','estimate','target_regime',label+' — 95% CI') for m,label in [('unsupported_count','Unsupported count'),('mg_exact','Conditional MG'),('target_success','Target success'),('supported_only_success','Supported-only success')]],synthetic=scope=='synthetic')
    summary={'complete':bool(artifacts.observation_status.isin(['valid_output','invalid_output']).all()),
             'scope':scope,
             'tables':list(TABLES),'figures':['figure_'+x for x in 'ABCDEFG']}
    (out/'export_manifest.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--artifacts',required=True); p.add_argument('--audit',required=True); p.add_argument('--stats',required=True); p.add_argument('--ranking',required=True); p.add_argument('--out',required=True)
    a=p.parse_args(); print(json.dumps(export(a.artifacts,a.audit,a.stats,a.ranking,a.out),indent=2))
