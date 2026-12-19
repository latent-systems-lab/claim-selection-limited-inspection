import numpy as np
import pytest
from audit_metrics import audit_summary, random_pass
from scientific_analysis import audit_matrix, ranking_diagnostics, decision_grid
from statistical_analysis import paired_contrast, cross_regime_contrast

def test_audit_outcomes_distinguish_conditional_and_joint():
    r=audit_summary([(1,1,.5),(1,0,1)])
    assert r['Pr_B']==.5 and r['Pr_P_given_B']==.5 and r['Pr_B_and_P']==.25
    assert r['Pr_B_given_P']==pytest.approx(1/3)
    assert audit_summary([(0,0,0)])['Pr_B_given_P'] is None

def test_tie_auc_and_single_class():
    r=ranking_diagnostics([1,1,2],[True,False,True],1)
    assert r['auc']==.75 and r['top_unsupported']==1
    assert ranking_diagnostics([1,2],[False,False],1)['auc'] is None

def test_policies_and_hybrid():
    a={'request_id':'x','selected_ids':['a','b','c','d'], 'selected_values':[4,3,2,1], 'selected_unsupported':[False,True,False,True],'pool_value_std':1}
    rows=audit_matrix(a,replays=4000,seed=5,alphas=(0,.5),raw_sigmas=(.25,))
    def get(policy,b,typ='',noise=None):
        return next(x for x in rows if x['policy']==policy and x['budget']==b and x['noise_type']==typ and x['noise']==noise)
    for b in range(5):
        assert get('noisy_value',b,'normalized',0.)['pass_probability']==get('value_targeted',b)['pass_probability']
        assert get('random_ranking',b,'control')['pass_probability']==pytest.approx(random_pass(4,2,b),abs=.04)
        assert all(x['pass_probability']==(1 if b==0 else 0) for x in rows if x['budget']==b and b in (0,4))
    assert get('hybrid_extended',3,'raw',.25)['pass_probability']==get('hybrid_historical_b3',3,'raw',.25)['pass_probability']
    assert rows==audit_matrix(a,replays=4000,seed=5,alphas=(0,.5),raw_sigmas=(.25,))

def test_scenario_and_matched_statistics():
    assert len(decision_grid(0))==40 and decision_grid(0)[0]['pvp']==1
    c={i:{'a':(i+1,1),'b':(i+3,1)} for i in range(8)}
    r=paired_contrast(c,{'a':-1,'b':1},replicates=100,sign_flips=100)
    assert r['estimate']==2 and r['ci_low']==2 and r['p_signflip'] is not None
    assert paired_contrast({1:{'a':(0,0),'b':(1,1)}},{'a':-1,'b':1},replicates=2)['estimate'] is None

def test_cache_resume(tmp_path, monkeypatch):
    import scientific_analysis as sa
    a={'request_id':'cache','selected_ids':['a','b'],'selected_values':[2.,1.], 'selected_unsupported':[False,True],'pool_value_std':.5}
    first=sa.cached_audit_matrix(a,tmp_path,replays=15)
    monkeypatch.setattr(sa,'audit_matrix',lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError('unexpected recompute')))
    assert sa.cached_audit_matrix(a,tmp_path,replays=15)==first
    assert len(list(tmp_path.glob('*.json')))==1

def test_hybrid_analytical_random_remainder():
    a={'request_id':'hybrid','selected_ids':['a','b','c','d'], 'selected_values':[4,3,2,1], 'selected_unsupported':[False,False,True,True],'pool_value_std':1}
    rows=audit_matrix(a,replays=20,alphas=(0,),raw_sigmas=())
    row=next(x for x in rows if x['policy']=='hybrid_extended' and x['budget']==2)
    assert row['pass_probability']==pytest.approx(1/3)
