"""Independent checks of the new exact baselines and paired ratio analysis."""
import itertools
import math
import numpy as np
import pytest
from posthoc_selection_robustness import (
    METRICS, CONTRASTS, enumerate_pool, outcome_pairs, divide,
    paired_distribution, summarize_contrast, prohibit_network,
)


def claim(i,value,supported):
    return {'claim_id':str(i),'value':value,'label':'SUPPORTS' if supported else 'REFUTES'}


def test_uniform_and_greedy_ties_do_not_use_labels():
    cs=[claim(i,1,i<6) for i in range(8)]
    out=enumerate_pool(cs,{'original':'6'})['original']
    assert out['greedy_highest_value']['eligible_subsets']==math.comb(8,6)
    assert np.allclose(out['uniform_selection']['pairs'],out['greedy_highest_value']['pairs'])
    assert out['uniform_selection']['pairs'][0,0]==1.5
    oracle=out['oracle_minimum_unsupported']
    assert oracle['eligible_subsets']==1 and oracle['pairs'][0,0]==0
    assert oracle['pairs'][METRICS.index('q_bad'),1]==0


def test_decimal_threshold_is_exact():
    cs=[claim(i,1.01,i<6) for i in range(8)]
    a=enumerate_pool(cs,{'original':'6.06'})['original']
    assert a['uniform_selection']['pairs'][2,0]==1
    with pytest.raises(AssertionError):enumerate_pool(cs,{'original':'6.060000000000001'})


def test_feasible_and_oracle_average_all_admissible_subsets():
    cs=[claim(i,2 if i>=6 else 1,i<6) for i in range(8)]
    out=enumerate_pool(cs,{'original':8})['original']
    assert out['uniform_feasible_selection']['pairs'][2,0]==1
    assert out['oracle_minimum_unsupported']['f_star']==2
    assert out['oracle_minimum_unsupported']['eligible_subsets']==math.comb(6,4)
    assert out['oracle_minimum_unsupported']['pairs'][METRICS.index('mg_exact'),0]==0


def test_uniform_audit_matches_independent_subset_enumeration():
    for f in range(7):
        selections=list(itertools.combinations(range(6),3))
        q=sum(all(i>=f for i in s) for s in selections)/len(selections)
        pair=outcome_pairs([f],[True],0)[0]
        assert pair[METRICS.index('pass_probability'),0]==q
        assert pair[METRICS.index('joint_bad_pass'),0]==(f>0)*q


def test_failed_target_conditional_gap_is_not_zero_imputation():
    a=outcome_pairs([0,2],[False,True],1)
    summed=a.sum(axis=0)
    assert divide(summed[:,0],summed[:,1])[METRICS.index('mg_exact')]==1
    b=outcome_pairs([0],[False],1).sum(axis=0)
    assert np.isnan(divide(b[:,0],b[:,1])[METRICS.index('mg_exact')])


def test_source_cluster_sums_preserve_pool_weights():
    pairs=np.zeros((3,1,1,2));pairs[:,0,0,0]=[0,0,1];pairs[:,0,0,1]=1
    draws,aggregated,names=paired_distribution(pairs,['a','a','b'],replicates=100)
    assert np.allclose(aggregated[:,0,0,1],[2,1])
    assert np.isclose(aggregated[:,0,0,0].sum()/aggregated[:,0,0,1].sum(),1/3)
    assert np.isin(draws,[0,1/3,1]).all()


def test_direct_contrast_algebra_and_unused_undefined_cells():
    w=np.array(CONTRASTS['risk_main'])-np.array(CONTRASTS['audit_main'])
    assert np.array_equal(w,CONTRASTS['risk_minus_audit'])
    point=np.tile(np.array([np.nan,2,5,np.nan])[:,None],(1,len(METRICS)))
    draws=np.repeat(point[None],20,axis=0)
    r=summarize_contrast(point,draws,w)
    assert all(x['estimate']==3 and x['ci_low']==3 and x['valid_bootstrap_replicates']==20 for x in r)


def test_undefined_bootstrap_denominators_are_counted():
    point=np.ones((2,len(METRICS)));draws=np.ones((10,2,len(METRICS)))
    draws[0,0,:]=np.nan
    rows=summarize_contrast(point,draws,np.array([-1,1]))
    assert all(x['valid_bootstrap_replicates']==9 and x['undefined_bootstrap_replicates']==1 for x in rows)


def test_network_guard():
    with pytest.raises(RuntimeError,match='Network is disabled'):prohibit_network()
