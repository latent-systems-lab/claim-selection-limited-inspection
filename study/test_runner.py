import json, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pytest
from run_ledger import Ledger
from runner import read_manifest, execute, reservation_bound

class MockProvider:
    def request(self,row,model):
        return {'raw_output':json.dumps({'synthetic':True,'units':[]}), 'model_returned':model,'usage':{'prompt_tokens':100,'completion_tokens':20,'completion_tokens_details':{'reasoning_tokens':10},'prompt_tokens_details':{'cached_tokens':50}},'latency_seconds':0.001}

def setup_ledger(p,shared=2250000,flagship=225000):
    l=Ledger(p/'ledger.sqlite'); l.cycle('nano_mini','verified-1',shared,True); l.cycle('flagship','verified-1',flagship,True); return l

def test_full_manifest_actual_runner_and_resume(tmp_path):
    rows,h=read_manifest(); l=setup_ledger(tmp_path)
    results=execute(rows,h,tmp_path,l,MockProvider(),bound=500,max_attempts=2,concurrency=16)
    assert results['completed']==2720 and not results['budget_exhausted']
    assert len(list((tmp_path/'responses').glob('*.json')))==2720
    assert execute(rows,h,tmp_path,l,MockProvider(),bound=500,max_attempts=2,concurrency=8)['dispatched']==0
    with l.db() as d:
        assert d.execute('SELECT COUNT(*) FROM attempts').fetchone()[0]==2720
        assert d.execute('SELECT SUM(charge) FROM attempts').fetchone()[0]==2720*120

def test_limits_cycles_unknown_and_reconcile(tmp_path):
    l=setup_ledger(tmp_path,1000,100)
    assert l.reserve('one','fp','gpt-5.4-nano',700,2)==1
    assert l.reserve('two','fp','gpt-5.4-mini',400,2)=='budget'
    assert l.reserve('three','fp','gpt-5.4',90,2)==1
    l.finish('one',1,'complete',None)
    l.finish('three',1,'complete',{'prompt_tokens':30,'completion_tokens':20})
    with pytest.raises(ValueError): l.cycle('nano_mini','next',1000,True)
    l.reconcile('one',1,600,True)
    with pytest.raises(ValueError): l.cycle('nano_mini','next',1000,False)
    l.cycle('nano_mini','next',1000,True)

def test_budget_exhaustion_and_resume(tmp_path):
    rows,h=read_manifest(); rows=[r for r in rows if r['model_id']=='gpt-5.4-nano'][:5]
    bound=max(reservation_bound(r,r['model_id'],500) for r in rows)
    l=setup_ledger(tmp_path,bound+240,1000)
    first=execute(rows,h,tmp_path,l,MockProvider(),bound=500,concurrency=1)
    assert first['budget_exhausted'] and first['completed']==3
    l.cycle('nano_mini','next',bound+240,True)
    second=execute(rows,h,tmp_path,l,MockProvider(),bound=500,concurrency=1)
    assert second['completed']==2

def test_fingerprint_mismatch(tmp_path):
    rows,h=read_manifest(); l=setup_ledger(tmp_path)
    execute(rows[:1],h,tmp_path,l,MockProvider(),bound=500)
    with pytest.raises(ValueError): execute(rows[:1],h,tmp_path,l,MockProvider(),bound=501)

def test_crashed_reservation_persists(tmp_path):
    l=setup_ledger(tmp_path); assert l.reserve('dead','fp','gpt-5.4-nano',1000,2)==1
    l=Ledger(tmp_path/'ledger.sqlite')
    assert l.reserve('dead','fp','gpt-5.4-nano',1000,2)=='skip'
    with pytest.raises(ValueError): l.cycle('nano_mini','next',1000,True)

def test_shared_budget_across_processes(tmp_path):
    import subprocess,sys
    l=setup_ledger(tmp_path,1000,1000)
    code="from run_ledger import Ledger; import sys; l=Ledger(sys.argv[1]); print(l.reserve(sys.argv[2],'fp',sys.argv[3],600,2))"
    p1=subprocess.Popen([sys.executable,'-c',code,str(tmp_path/'ledger.sqlite'),'p1','gpt-5.4-nano'],cwd=Path(__file__).resolve().parent,stdout=subprocess.PIPE,text=True)
    p2=subprocess.Popen([sys.executable,'-c',code,str(tmp_path/'ledger.sqlite'),'p2','gpt-5.4-mini'],cwd=Path(__file__).resolve().parent,stdout=subprocess.PIPE,text=True)
    values=[p1.communicate(timeout=30)[0].strip(),p2.communicate(timeout=30)[0].strip()]
    assert sorted(values)==['1','budget']
    assert l.reserve('other','fp','gpt-5.4',900,2)==1

def test_retry_accounted_and_malformed_is_preserved(tmp_path):
    rows,h=read_manifest(); row=rows[0]; l=setup_ledger(tmp_path)
    class RateLimit(Exception):
        status_code=429
        usage={'prompt_tokens':1,'completion_tokens':0}
    class RetryOnce:
        calls=0
        def request(self,row,model):
            self.calls+=1
            if self.calls==1: raise RateLimit()
            return {'raw_output':'not-json','model_returned':model,'usage':{'prompt_tokens':30,'completion_tokens':7}}
    result=execute([row],h,tmp_path,l,RetryOnce(),bound=500,concurrency=1)
    assert result['completed']==1 and result['dispatched']==2
    assert json.loads((tmp_path/'responses'/f"{row['request_id']}.json").read_text())['raw_output']=='not-json'
    with l.db() as d:
        assert d.execute('SELECT charge FROM attempts ORDER BY attempt').fetchall()==[(1,),(37,)]

def test_retry_without_usage_reserves_full_amount(tmp_path):
    rows,h=read_manifest(); row=rows[0]; l=setup_ledger(tmp_path)
    class RateLimit(Exception): status_code=429
    class RetryOnce:
        calls=0
        def request(self,row,model):
            self.calls+=1
            if self.calls==1: raise RateLimit()
            return {'raw_output':'{}','model_returned':model,'usage':{'prompt_tokens':3,'completion_tokens':2}}
    assert execute([row],h,tmp_path,l,RetryOnce(),concurrency=1)['completed']==1
    with l.db() as d:
        states=d.execute('SELECT state,charge,bound FROM attempts ORDER BY attempt').fetchall()
    assert states[0][0:2]==('uncertain',None) and states[0][2]>12000 and states[1][1]==5
    l.reconcile(row['request_id'],1,0,False)
    with l.db() as d: assert d.execute('SELECT state FROM jobs').fetchone()[0]=='complete'

def test_timeout_retry_and_write_failure_retains_reservation(tmp_path,monkeypatch):
    import runner
    rows,h=read_manifest(); row=rows[0]; l=setup_ledger(tmp_path)
    class TimeoutProvider:
        calls=0
        def request(self,row,model):
            self.calls+=1
            if self.calls==1: raise TimeoutError()
            return {'raw_output':'{}','model_returned':model,'usage':{'prompt_tokens':3,'completion_tokens':2}}
    monkeypatch.setattr(runner.time,'sleep',lambda _:None)
    assert execute([row],h,tmp_path,l,TimeoutProvider(),concurrency=1)['completed']==1
    assert l.status()['attempts'][0][2] in ('settled','uncertain')
    other=tmp_path/'second'; l2=setup_ledger(other)
    def fail(*args): raise OSError('synthetic disk failure')
    monkeypatch.setattr(runner,'atomic_json',fail)
    with pytest.raises(OSError): execute([row],h,other,l2,MockProvider(),concurrency=1)
    assert l2.status()['jobs']==[('in_flight',1)]

def test_live_pool_drift_guard(tmp_path):
    from runner import verify_historical_pool
    source=tmp_path/'altered.parquet'; source.write_bytes(b'changed source')
    with pytest.raises(ValueError,match='source hash mismatch'): verify_historical_pool(source)

def test_retry_after_above_limit_stops_without_early_retry(tmp_path,monkeypatch):
    import runner
    rows,h=read_manifest(); row=rows[0]; l=setup_ledger(tmp_path)
    class Response: headers={'retry-after':'121'}
    class RateLimit(Exception): status_code=429; response=Response(); usage={'prompt_tokens':0,'completion_tokens':0}
    class Provider:
        calls=0
        def request(self,row,model): self.calls+=1; raise RateLimit()
    provider=Provider(); monkeypatch.setattr(runner.time,'sleep',lambda _:pytest.fail('must not sleep or retry'))
    result=execute([row],h,tmp_path,l,provider,concurrency=1)
    assert provider.calls==1 and result['failed']==1
    rec=json.loads((tmp_path/'responses'/f"{row['request_id']}.json").read_text())
    assert rec['retry_after_exceeds_limit'] and rec['retry_after_seconds']==121

def test_concurrent_recovery_is_idempotent_only_for_matching_usage(tmp_path,monkeypatch):
    import runner, threading
    rows,h=read_manifest(); row=rows[0]; l=setup_ledger(tmp_path)
    written=threading.Event(); release=threading.Event(); orig=runner.atomic_json
    def pause_after_response(path,value):
        orig(path,value)
        if Path(path).name == row['request_id']+'.json':
            written.set()
            assert release.wait(30)
    monkeypatch.setattr(runner,'atomic_json',pause_after_response)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first=pool.submit(execute,[row],h,tmp_path,l,MockProvider(),False,500,2,1)
        assert written.wait(30)
        second=execute([row],h,tmp_path,Ledger(tmp_path/'ledger.sqlite'),MockProvider(),bound=500,concurrency=1)
        assert second['dispatched']==0
        release.set()
        assert first.result(timeout=30)['completed']==1
    with l.db() as d:
        assert d.execute('SELECT charge FROM attempts').fetchall()==[(120,)]
    with pytest.raises(ValueError):
        l.finish(row['request_id'],1,'complete',{'prompt_tokens':101,'completion_tokens':19})


def test_offline_preflight_verifies_historical_pool(monkeypatch,capsys):
    import runner,sys
    called=[]
    monkeypatch.setattr(runner,'verify_historical_pool',lambda:called.append(True) or 'verifiedhash')
    monkeypatch.setattr(sys,'argv',['runner.py','preflight'])
    runner.main()
    assert called==[True] and 'verifiedhash' in capsys.readouterr().out
