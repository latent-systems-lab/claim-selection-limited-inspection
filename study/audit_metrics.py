"""Deterministic composition and inspection estimands, without inference."""
from __future__ import annotations

import math
from typing import Iterable


def random_pass(n: int, f: int, b: int) -> float:
    if not 0 <= f <= n or not 0 <= b <= n:
        raise ValueError('Require 0 <= f,b <= n')
    return math.comb(n-f,b)/math.comb(n,b) if b<=n-f else 0.0


def rank_values(claims, budget, reverse=False):
    """Claims contain only (id, value); the ranking never receives labels."""
    if not 0 <= budget <= len(claims): raise ValueError('invalid budget')
    if len({x[0] for x in claims}) != len(claims): raise ValueError('duplicate ids')
    return [cid for cid, value in sorted(claims, key=lambda x: ((x[1] if reverse else -x[1]), x[0]))[:budget]]


def audit_summary(records):
    """records=(target success, unsupported count, pass probability)."""
    records=list(records)
    if not records: raise ValueError('no observations')
    for t,f,q in records:
        if t not in (0,1,False,True) or f < 0 or not 0<=q<=1: raise ValueError('invalid record')
    n=len(records); bad=sum(f>0 for _,f,_ in records)
    ppass=sum(q for _,_,q in records); tp=sum(t*q for t,_,q in records)
    bp=sum((f>0)*q for _,f,q in records); tbp=sum(t*(f>0)*q for t,f,q in records)
    return {'Pr_B':bad/n,'Pr_T':sum(t for t,_,_ in records)/n,'Pr_P':ppass/n,
            'Pr_P_given_B':bp/bad if bad else None,'Pr_B_and_P':bp/n,
            'Pr_T_B_P':tbp/n,'Pr_T_P':tp/n,'Pr_B_given_P':bp/ppass if ppass else None,
            'Pr_B_given_T_P':tbp/tp if tp else None,'E_f_times_pass':sum(f*q for _,f,q in records)/n}


def posterior_scenario(prior, q, loss_value_ratio):
    if not 0<=prior<=1 or not 0<=q<=1 or loss_value_ratio<0:
        raise ValueError('invalid scenario')
    denom=prior+(1-prior)*q
    pvp=prior/denom if denom else None
    gamma=loss_value_ratio/(1+loss_value_ratio)
    return {'pvp':pvp, 'gamma':gamma, 'accept':pvp>=gamma if pvp is not None else None}
