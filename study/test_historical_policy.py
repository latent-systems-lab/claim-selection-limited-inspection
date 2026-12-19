import pytest
from scientific_analysis import audit_matrix

def test_raw_noise_levels_and_historical_all_budgets():
    a={'request_id':'h','selected_ids':list('abcdef'), 'selected_values':[6,5,4,3,2,1],
       'selected_unsupported':[False,False,True,True,True,True], 'pool_value_std':1}
    rows=audit_matrix(a,replays=10000)
    raw={x['noise'] for x in rows if x['policy']=='noisy_value' and x['noise_type']=='raw'}
    assert raw=={.1,.25,.5}
    for b in (2,3,5):
        r=next(x for x in rows if x['policy']=='hybrid_historical_one_core' and x['budget']==b)
        assert 0<=r['pass_probability']<=1
    # one safe core and one random draw differs from two safe targeted cores:
    # at b=4, historical escapes with probability zero here, extension also
    # zero; use b=2 on a distinct three-unsupported configuration below.

def test_one_core_historical_is_not_extended_two_core():
    a={'request_id':'h2','selected_ids':list('abcdef'), 'selected_values':[60,50,40,30,20,10],
       'selected_unsupported':[False,False,True,True,False,False], 'pool_value_std':1}
    rows=audit_matrix(a,replays=100,alphas=(),raw_sigmas=(.25,))
    h=next(x for x in rows if x['policy']=='hybrid_historical_one_core' and x['budget']==4)
    e=next(x for x in rows if x['policy']=='hybrid_extended' and x['budget']==4)
    assert h['pass_probability']==pytest.approx(0.1) # choose 3 good from 5 remaining
    assert e['pass_probability']==pytest.approx(1/6) # choose 2 good from 4 remaining

