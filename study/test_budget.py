from concurrent.futures import ThreadPoolExecutor
import sqlite3
import pytest
from budget import Budget


def test_shared_and_concurrent_reservations(tmp_path):
    ledger=Budget(tmp_path/'ledger.sqlite')
    def reserve(i): return ledger.reserve(str(i),'gpt-5.4-nano' if i%2 else 'gpt-5.4-mini',10,35)
    with ThreadPoolExecutor(max_workers=10) as ex: results=list(ex.map(reserve,range(10)))
    assert sum(results)==3
    assert ledger.reserve('flagship','gpt-5.4',20,35)


def test_settled_and_unknown(tmp_path):
    ledger=Budget(tmp_path/'ledger.sqlite')
    assert ledger.reserve('a','gpt-5.4-nano',20,30)
    ledger.settle('a',10)
    assert ledger.reserve('b','gpt-5.4-mini',20,30)
    ledger.settle('b')
    assert not ledger.reserve('c','gpt-5.4-mini',1,30)
    with pytest.raises(ValueError): ledger.settle('a',2)
