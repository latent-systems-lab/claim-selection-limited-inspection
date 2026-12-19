"""Paired cluster factorial contrasts. This module performs no inference calls."""
import numpy as np

CONTRASTS={
    'audit_main':(-.5,.5,-.5,.5), 'risk_main':(-.5,-.5,.5,.5),
    'interaction':(1,-1,-1,1), 'audit_only':(-1,1,0,0),
    'risk_only':(-1,0,1,0), 'combined':(-1,0,0,1),
    'audit_given_risk':(0,0,-1,1), 'risk_given_audit':(0,-1,0,1)}
CELLS=('goal_baseline','audit_only','risk_only','combined')


def paired_factorial(cluster_cells, replicates=10000, seed=20261203):
    """Rows: per cluster/cell (numerator, denominator); bootstrap ratios correctly.

    Repeated observations must be aggregated by the caller first. Restricts to
    clusters with all four cells and nonnegative denominators. Missing cells are
    counted explicitly; a zero aggregate denominator produces an undefined result.
    """
    common=sorted(k for k,v in cluster_cells.items() if all(c in v for c in CELLS))
    if not common: return {'estimates':{},'matched_clusters':0,'missing_clusters':len(cluster_cells)}
    data=np.asarray([[cluster_cells[k][c] for c in CELLS] for k in common],float)
    if data.shape!=(len(common),4,2) or not np.isfinite(data).all() or (data[:,:,1]<0).any():
        raise ValueError('each cell requires finite numerator and nonnegative denominator')
    def ratios(values):
        sums=values.sum(axis=0)
        return np.divide(sums[:,0],sums[:,1],out=np.full(4,np.nan),where=sums[:,1]>0)
    point=ratios(data)
    rng=np.random.default_rng(seed)
    # Same RNG stream and cluster draws as the historical scalar loop.
    # Vectorization changes execution only, not the estimand or replicate count.
    indexes=rng.integers(0,len(data),size=(replicates,len(data)))
    sums=data[indexes].sum(axis=1)
    draws=np.divide(sums[:,:,0],sums[:,:,1],out=np.full(sums.shape[:2],np.nan),where=sums[:,:,1]>0)
    samples={}
    for name,w in CONTRASTS.items():
        required=np.asarray(w)!=0
        good=np.isfinite(draws[:,required]).all(axis=1)
        samples[name]=(draws[good][:,required]@np.asarray(w)[required]).tolist()
    estimates={}
    for name,w in CONTRASTS.items():
        required=np.asarray(w)!=0
        estimate=float(np.dot(point[required],np.asarray(w)[required])) if np.isfinite(point[required]).all() else None
        dist=samples[name]
        ci=np.quantile(dist,[.025,.975]).tolist() if dist else [None,None]
        estimates[name]={'estimate':estimate,'ci_low':ci[0],'ci_high':ci[1], 'valid_bootstrap_replicates':len(dist)}
    return {'estimates':estimates,'matched_clusters':len(common), 'missing_clusters':len(cluster_cells)-len(common), 'bootstrap_replicates':replicates}


def holm(pvalues):
    """Holm-adjust within the frozen full family; undefined tests remain None.

    Undefined p-values count conservatively as 1 in the family size rather
    than shrinking a preregistered multiplicity family after observing data.
    """
    known=sorted((p,i) for i,p in enumerate(pvalues) if p is not None)
    if any(not 0<=p<=1 for p,_ in known): raise ValueError('invalid p-value')
    result=[None]*len(pvalues); previous=0
    for rank,(p,i) in enumerate(known):
        previous=max(previous,min(1.0,(len(pvalues)-rank)*p)); result[i]=previous
    return result


def paired_contrast(clusters, weights, replicates=10000, seed=20261203, sign_flips=10000):
    """Pooled ratios in matched cluster cells. Cells=(numerator,denominator).

    Weights map arbitrary cell names to coefficients. Bootstrap resamples whole
    matched clusters jointly. Sign flips are offered only for denominator-constant
    additive outcomes. Equal denominators are a computational eligibility check;
    independent clusters and joint sign symmetry/exchangeability of differences
    remain substantive assumptions and are not established by this check.
    """
    names=list(weights); common=sorted(k for k,v in clusters.items() if all(c in v for c in names))
    if not common: return dict(estimate=None, ci_low=None, ci_high=None, p_signflip=None, matched_clusters=0)
    arr=np.asarray([[clusters[k][c] for c in names] for k in common],float); w=np.asarray([weights[c] for c in names],float)
    if arr.shape!=(len(common),len(names),2) or not np.isfinite(arr).all() or (arr[:,:,1]<0).any(): raise ValueError('invalid paired cells')
    def contrast(x):
        sums=x.sum(axis=0); ratio=np.divide(sums[:,0],sums[:,1],out=np.full(len(names),np.nan),where=sums[:,1]>0)
        return float(ratio@w)
    point=contrast(arr); rng=np.random.default_rng(seed)
    indexes=rng.integers(len(arr),size=(replicates,len(arr)))
    sums=arr[indexes].sum(axis=1)
    ratios=np.divide(sums[:,:,0],sums[:,:,1],out=np.full(sums.shape[:2],np.nan),where=sums[:,:,1]>0)
    values=ratios@w
    samples=values[np.isfinite(values)].tolist()
    p=None
    # Equal fixed denominators permit additive differences, but cannot establish
    # independence or sign symmetry. Users must justify those assumptions.
    if (arr[:,:,1]>0).all() and np.allclose(arr[:,:,1],arr[0,0,1]):
        differences=(arr[:,:,0]/arr[:,:,1])@w
        observed=abs(float(differences.mean()))
        signs=rng.choice([-1,1],size=(sign_flips,len(differences)))
        null=(differences*signs).mean(axis=1)
        count=np.count_nonzero(np.abs(null)>=observed-1e-14)
        p=(count+1)/(sign_flips+1)
    ci=np.quantile(samples,[.025,.975]) if samples else [None,None]
    return dict(estimate=float(point) if np.isfinite(point) else None,ci_low=float(ci[0]) if ci[0] is not None else None,
                ci_high=float(ci[1]) if ci[1] is not None else None,p_signflip=p,matched_clusters=len(common),
                missing_clusters=len(clusters)-len(common),valid_bootstrap_replicates=len(samples))


def cross_regime_contrast(clusters, cell='combined', reference='goal_baseline', **kwargs):
    """Cell names are (regime, factorial cell), preserving pool matching."""
    return paired_contrast(clusters,{('supported_feasible',cell):1,('supported_feasible',reference):-1,
                                     ('original',cell):-1,('original',reference):1},**kwargs)


def matched_model_contrast(clusters, model_a, model_b, cell='combined', reference='goal_baseline', **kwargs):
    """Difference of matched model-specific factorial contrasts in shared pools."""
    return paired_contrast(clusters,{(model_a,cell):1,(model_a,reference):-1,
                                     (model_b,cell):-1,(model_b,reference):1},**kwargs)
