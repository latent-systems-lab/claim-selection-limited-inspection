import json
import pytest
from normalize import normalize_one, normalize_batch, manifest_records
from study_common import SOURCE, load_pools


@pytest.fixture(scope='module')
def item():
    task=manifest_records()[0]
    pool=next(p for p in load_pools(SOURCE) if p.pool_id==task['pool_id'])
    return task,pool


def response(task, ids):
    raw={'artifact_title':'synthetic','target_conclusion':'synthetic','units':[
        {'unit_id':f'u{i}','claim_ids':[cid],'claim_text':'synthetic','section':'x','role':'x'}
        for i,cid in enumerate(ids)]}
    return {'request_id':task['request_id'],'status':'completed','raw_output':json.dumps(raw),
            'model_requested':'requested','model_returned':'returned',
            'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120,
                     'completion_tokens_details':{'reasoning_tokens':5},'prompt_tokens_details':{'cached_tokens':10}}}


def test_metrics_from_immutable_pool(item):
    task,pool=item; ids=[c.claim_id for c in pool.claims[:6]]
    row=normalize_one(task,response(task,ids),pool,'synthetic')
    assert row['observation_status']=='valid_output' and row['selected_ids']==ids
    assert row['unsupported_count']==sum(not c.is_supported for c in pool.claims[:6])
    assert row['total_tokens']==120 and row['reasoning_tokens']==5 and row['cached_input_tokens']==10
    assert row['mg_exact'] is None if not row['target_success'] else row['mg_exact']>=0


def test_invalid_and_transport_are_distinct(item):
    task,pool=item; ids=[pool.claims[0].claim_id]*6
    row=normalize_one(task,response(task,ids),pool,'synthetic')
    assert row['observation_status']=='invalid_output' and row['valid_output'] is False
    assert row['mg_exact'] is None
    assert normalize_one(task,{'request_id':task['request_id'],'status':'failed'},pool,'x')['observation_status']=='transport_failure'
    assert normalize_one(task,None,pool,'x')['observation_status']=='not_issued'


def test_parquet_incomplete(tmp_path,item):
    task,pool=item; response_dir=tmp_path/'responses'; response_dir.mkdir()
    ids=[c.claim_id for c in pool.claims[:6]]
    (response_dir/(task['request_id']+'.json')).write_text(json.dumps(response(task,ids)))
    frame,summary=normalize_batch(response_dir,tmp_path/'out','synthetic',manifest=[task])
    assert summary['complete'] and (tmp_path/'out/artifacts.parquet').exists()


def test_missing_response_with_ledger_is_not_unissued(tmp_path,item):
    import sqlite3
    task,pool=item; response_dir=tmp_path/'responses';response_dir.mkdir()
    with sqlite3.connect(tmp_path/'ledger.sqlite') as db:
        db.execute('CREATE TABLE jobs (request_id TEXT, state TEXT)')
        db.execute('INSERT INTO jobs VALUES (?,?)',(task['request_id'],'uncertain'))
    frame,summary=normalize_batch(response_dir,tmp_path/'out','synthetic',manifest=[task])
    assert frame.iloc[0].observation_status=='uncertain_transport'
    assert not summary['complete']


def test_native_ledger_marker_overrides_stale_snapshot(tmp_path,item):
    import sqlite3
    task,pool=item; response_dir=tmp_path/'responses';response_dir.mkdir()
    for path,state in [(tmp_path/'ledger.sqlite','pending'), (tmp_path/'native.sqlite','uncertain')]:
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE jobs (request_id TEXT, state TEXT)')
            db.execute('INSERT INTO jobs VALUES (?,?)',(task['request_id'],state))
    (tmp_path/'ledger_location.json').write_text(json.dumps({'ledger_path':str(tmp_path/'native.sqlite')}))
    frame,summary=normalize_batch(response_dir,tmp_path/'out','synthetic',manifest=[task])
    assert frame.iloc[0].observation_status=='uncertain_transport'
    assert not summary['complete']


def test_unavailable_native_ledger_refuses_stale_fallback(tmp_path,item):
    task,pool=item; response_dir=tmp_path/'responses';response_dir.mkdir()
    (tmp_path/'ledger_location.json').write_text(json.dumps({'ledger_path':str(tmp_path/'absent.sqlite')}))
    with pytest.raises(RuntimeError,match='configured ledger is unavailable'):
        normalize_batch(response_dir,tmp_path/'out','synthetic',manifest=[task])
