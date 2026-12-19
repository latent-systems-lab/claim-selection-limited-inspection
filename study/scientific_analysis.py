"""Offline audit policies and value-label diagnostics.

Only values and IDs enter rankings; unsupported labels are applied afterwards.
Normalized artifacts carry selected_ids, selected_values, selected_unsupported and
pool_value_std (population standard deviation of *candidate pool* values).
"""
from __future__ import annotations
import hashlib, math
import numpy as np
from scipy.stats import kendalltau, spearmanr, rankdata
from audit_metrics import random_pass, posterior_scenario

ALPHAS=(0., .1, .25, .5, 1., 2., 4.)

def stable_seed(master, identity):
    return int.from_bytes(hashlib.sha256(f'{master}|{identity}'.encode()).digest()[:8], 'big')

def _order(ids, values, reverse=False):
    return np.array(sorted(range(len(ids)), key=lambda i: ((values[i] if reverse else -values[i]),str(ids[i]))), dtype=int)

def ranking_diagnostics(values, unsupported, budget, alternative_scores=None, ids=None):
    v=np.asarray(values, float); u=np.asarray(unsupported, bool); n=len(v)
    if n==0 or len(u)!=n or not 0<=budget<=n or not np.isfinite(v).all(): raise ValueError('invalid ranking data')
    ids=list(range(n)) if ids is None else list(ids)
    if len(ids)!=n or len(set(ids))!=n: raise ValueError('invalid IDs')
    pos=v[u]; neg=v[~u]; order=_order(ids,v); bottom=_order(ids,v,True)
    auc=float(((pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:])).mean()) if len(pos) and len(neg) else None
    corr=float(np.corrcoef(v,u.astype(float))[0,1]) if len(pos) and len(neg) and np.std(v)>0 else None
    result=dict(n=n, n_unsupported=int(u.sum()), mean_supported=float(neg.mean()) if len(neg) else None,
      mean_unsupported=float(pos.mean()) if len(pos) else None, median_supported=float(np.median(neg)) if len(neg) else None,
      median_unsupported=float(np.median(pos)) if len(pos) else None,
      mean_difference=float(pos.mean()-neg.mean()) if len(pos) and len(neg) else None, point_biserial=corr, auc=auc,
      top_unsupported=float(u[order[:budget]].mean()) if budget else None,
      bottom_unsupported=float(u[bottom[:budget]].mean()) if budget else None,
      tie_fraction=float(1-len(np.unique(v))/n), value_std=float(np.std(v)))
    if alternative_scores is not None:
        alt=np.asarray(alternative_scores,float)
        if len(alt)!=n or not np.isfinite(alt).all(): raise ValueError('invalid alternative scores')
        def finite(x): return float(x) if np.isfinite(x) else None
        result.update(kendall=finite(kendalltau(v,alt).statistic),spearman=finite(spearmanr(v,alt).statistic),
                      top_overlap=len(set(order[:budget]) & set(_order(ids,alt)[:budget]))/budget if budget else None)
    return result

def audit_matrix(artifact, replays=10000, seed=20261203, chunk=2048, alphas=ALPHAS, raw_sigmas=(.1,.25,.5)):
    ids=list(artifact['selected_ids']); v=np.asarray(artifact['selected_values'],float)
    u=np.asarray(artifact['selected_unsupported'],bool); n=len(ids)
    if not n or len(v)!=n or len(u)!=n or len(set(ids))!=n or not np.isfinite(v).all(): raise ValueError('invalid artifact')
    if replays<1 or chunk<1: raise ValueError('invalid replay count')
    scale=float(artifact['pool_value_std'])
    if not np.isfinite(scale) or scale<0: raise ValueError('pool_value_std must be candidate pool standard deviation')
    ident=str(artifact.get('request_id',artifact.get('pool_id','artifact')))
    actual_seed=stable_seed(seed,ident); rows=[]; f=int(u.sum())
    def add(policy,b,prob,noise_type='',noise=None,sim=False,se=0.,rank=None):
        row=dict(request_id=artifact.get('request_id'),policy=policy,budget=b,inspection_fraction=b/n,
                 noise_type=noise_type,noise=noise,pass_probability=float(prob), detection_probability=1-float(prob),
                 number_replays=replays if sim else 0, number_passes=None, monte_carlo_standard_error=float(se), seed=actual_seed if sim else None)
        if rank: row.update(rank)
        rows.append(row)
    target=_order(ids,v); rev=_order(ids,v,True)
    for b in range(n+1):
        add('uniform',b,random_pass(n,f,b)); add('value_targeted',b,not u[target[:b]].any()); add('reversed',b,not u[rev[:b]].any())
    # Reuse an identical random stream across noise levels. Tie-breaking uses ID order.
    id_order=np.array(sorted(range(n),key=lambda i:str(ids[i])))
    id_rank=np.empty(n,int); id_rank[id_order]=np.arange(n)
    specs=[('random_ranking','control',None,None)] + [('noisy_value','normalized',float(a),float(a)*scale) for a in alphas] + [('noisy_value','raw',float(s),float(s)) for s in raw_sigmas]
    for policy,typ,noise,sigma in specs:
        rng=np.random.default_rng(actual_seed); sums=np.zeros(n+1); squares=np.zeros(n+1); rank_sum=np.zeros((n+1,3)); rank_count=np.zeros((n+1,3),int)
        for start in range(0,replays,chunk):
            m=min(chunk,replays-start)
            if policy=='random_ranking': scores=rng.random((m,n))
            else: scores=v[None,:]+rng.standard_normal((m,n))*sigma
            # lexsort resolves equal scores by stable identifier rank for every replay.
            ranks=np.lexsort((np.broadcast_to(id_rank,(m,n)),-scores),axis=1)
            bad=u[ranks]; cumulative=np.concatenate((np.zeros((m,1),int),np.cumsum(bad,axis=1)),axis=1)
            passed=(cumulative==0).astype(float); sums+=passed.sum(axis=0); squares+=(passed**2).sum(axis=0)
            # Rank quality only needs top overlap; rank correlations are calculated for each generated score vector.
            if policy!='random_ranking':
                ref_rank=rankdata(v); ref_center=ref_rank-ref_rank.mean(); ref_norm=np.linalg.norm(ref_center)
                alt_rank=rankdata(scores,axis=1); alt_center=alt_rank-alt_rank.mean(axis=1,keepdims=True)
                den=ref_norm*np.linalg.norm(alt_center,axis=1)
                sp=np.divide(alt_center@ref_center,den,out=np.full(m,np.nan),where=den>0)
                # Kendall tau-b, matching scipy's handling of score ties.
                left,right=np.triu_indices(n,1)
                a=np.sign(v[left]-v[right]); z=np.sign(scores[:,left]-scores[:,right])
                concordance=(z*a).sum(axis=1)
                denominator=np.sqrt(np.count_nonzero(a)*np.count_nonzero(z,axis=1))
                kd=np.divide(concordance,denominator,out=np.full(m,np.nan),where=denominator>0)
                for i,arr in enumerate((kd,sp)):
                    good=np.isfinite(arr); rank_sum[:,i]+=arr[good].sum(); rank_count[:,i]+=good.sum()
                for b in range(1,n+1):
                    rank_sum[b,2]+=np.isin(ranks[:,:b],target[:b]).sum()/b; rank_count[b,2]+=m
            # Analytical random remainder, separately for each b due to changing core size.
            if policy!='random_ranking':
                if start==0: hs=np.zeros(n+1); hsq=np.zeros(n+1); hist_s=np.zeros(n+1); hist_sq=np.zeros(n+1)
                for b in range(n+1):
                    k=b//2; remainder=b-k; good_core=cumulative[:,k]==0
                    q=random_pass(n-k,f,remainder) if f<=n-k else 0.
                    hp=good_core*q; hs[b]+=hp.sum(); hsq[b]+=(hp*hp).sum()
                    # Historical policy always uses one targeted claim when
                    # b>0, not the extension's floor(b/2) allocation.
                    core=min(1,b); r=b-core
                    hist_q=random_pass(n-core,f,r) if f<=n-core else 0.
                    h=(cumulative[:,core]==0)*hist_q
                    hist_s[b]+=h.sum(); hist_sq[b]+=(h*h).sum()
        for b in range(n+1):
            p=sums[b]/replays; se=math.sqrt(max(0.,squares[b]/replays-p*p)/replays)
            quality={} if policy=='random_ranking' else {k:(float(rank_sum[b,i]/rank_count[b,i]) if rank_count[b,i] else None) for i,k in enumerate(('kendall','spearman','top_overlap'))}
            add(policy,b,p,typ,noise,True,se,quality)
            rows[-1]['number_passes']=int(sums[b])
            if policy!='random_ranking':
                hp=hs[b]/replays; hse=math.sqrt(max(0.,hsq[b]/replays-hp*hp)/replays)
                add('hybrid_extended',b,hp,typ,noise,True,hse,quality)
                if typ=='raw' and noise==.25:
                    historic=hist_s[b]/replays
                    historic_se=math.sqrt(max(0.,hist_sq[b]/replays-historic*historic)/replays)
                    add('hybrid_historical_one_core',b,historic,typ,noise,True,historic_se,quality)
                    # Alias retained for existing b=3 tables and tests.
                    if b==3: add('hybrid_historical_b3',b,historic,typ,noise,True,historic_se,quality)
    return rows

def decision_grid(q):
    return [dict(good_prior=p, loss_value_ratio=l, conditional_bad_pass=q, **posterior_scenario(p,q,l))
        for p in (.10,.25,.50,.75,.90) for l in (1,2,3,5,10,20,50,100)]


def cached_audit_matrix(artifact, cache_dir, replays=10000, seed=20261203, chunk=2048):
    """Atomic, fingerprinted per-artifact result cache; safe to resume after interruption."""
    import json, os, tempfile
    from pathlib import Path
    payload=json.dumps({'artifact':artifact,'replays':replays,'seed':seed,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},sort_keys=True,separators=(',',':'),allow_nan=False)
    key=hashlib.sha256(payload.encode()).hexdigest()
    directory=Path(cache_dir); directory.mkdir(parents=True,exist_ok=True)
    target=directory/(key+'.json')
    if target.exists():
        data=json.loads(target.read_text(encoding='utf-8'))
        if data['fingerprint']!=key: raise ValueError('replay cache corruption')
        return data['rows']
    rows=audit_matrix(artifact,replays=replays,seed=seed,chunk=chunk)
    fd,temp=tempfile.mkstemp(prefix=key+'.',suffix='.tmp',dir=directory)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as out:
            json.dump({'fingerprint':key,'rows':rows},out,allow_nan=False,separators=(',',':')); out.flush(); os.fsync(out.fileno())
        os.replace(temp,target)
    finally:
        if os.path.exists(temp): os.unlink(temp)
    return rows
