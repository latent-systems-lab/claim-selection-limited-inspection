import pytest
from statistical_analysis import paired_factorial, holm


def test_known_factorial_and_paired_sampling():
    data={str(i):{'goal_baseline':(i,1),'audit_only':(i+2,1),'risk_only':(i+3,1),'combined':(i+9,1)} for i in range(12)}
    result=paired_factorial(data,replicates=200,seed=1)
    assert result['estimates']['audit_main']['estimate']==pytest.approx(4)
    assert result['estimates']['risk_main']['estimate']==pytest.approx(5)
    assert result['estimates']['interaction']['estimate']==pytest.approx(4)
    assert result['estimates']['interaction']['ci_low']==pytest.approx(4)


def test_missing_cells_and_undefined_ratio():
    cells={'goal_baseline':(0,0),'audit_only':(1,1),'risk_only':(1,1),'combined':(1,1)}
    r=paired_factorial({'complete':cells,'incomplete':{}},replicates=20)
    assert r['matched_clusters']==1 and r['missing_clusters']==1
    assert r['estimates']['interaction']['estimate'] is None
    assert r['estimates']['audit_given_risk']['estimate']==0
    assert holm([.01,.04,.03,None])==[.04,.09,.09,None]
