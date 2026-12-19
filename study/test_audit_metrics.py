import itertools
import math

import pytest
from audit_metrics import random_pass, rank_values, audit_summary, posterior_scenario


def test_random_exact_enumeration():
    for n in range(1,8):
        for f in range(n+1):
            for b in range(n+1):
                choices=list(itertools.combinations(range(n),b))
                actual=sum(all(i>=f for i in c) for c in choices)/len(choices)
                assert random_pass(n,f,b)==pytest.approx(actual)


def test_rank_ties_and_budget():
    claims=[('c',1),('b',2),('a',2)]
    assert rank_values(claims,2)==['a','b']
    assert rank_values(claims,2,reverse=True)==['c','a']
    with pytest.raises(ValueError): rank_values(claims,4)


def test_conditional_and_joint():
    r=audit_summary([(1,1,.5),(0,0,1)])
    assert r['Pr_B']==.5 and r['Pr_P_given_B']==.5 and r['Pr_B_and_P']==.25
    assert r['Pr_T_B_P']==r['Pr_T_P']==.25
    assert audit_summary([(1,0,1)])['Pr_P_given_B'] is None
    assert audit_summary([(0,1,0)])['Pr_B_given_P'] is None
    assert posterior_scenario(0,0,1)['pvp'] is None
    assert posterior_scenario(.5,0,10)['pvp']==1
