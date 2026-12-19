"""Normalize frozen-manifest observations using immutable historical pools."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from study_common import ROOT, SOURCE, best, d, file_digest, load_pools, sha
from src.llm.parse_outputs import _json_payload
from src.factorial_study.common import validate_factorial_contract


MANIFESTS=ROOT.parent/'configs/manifests'

def manifest_records(path=MANIFESTS/'requests.jsonl'):
    expected=(MANIFESTS/'requests.sha256').read_text(encoding='utf-8').split()[0]
    if file_digest(path)!=expected:
        raise ValueError('Frozen manifest checksum mismatch')
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def normalize_one(task, response, pool, batch_id):
    if sha(pool.model_dump(mode='json')) != task['pool_hash']:
        raise ValueError('Historical pool hash mismatch: '+task['pool_id'])
    row={**task,'batch_id':batch_id,'historical_or_new':'new','dataset':'FEVEROUS',
         'model_requested':task['model_id'],'model_returned':None,'reasoning_effort':'low',
         'parent_pool_id':task['pool_id'],'cluster_id':task['pool_id'],
         'output_length_required':6,'output_length_actual':None,'valid_output':None,
         'invalid_reason':None,'observation_status':'not_issued','selected_ids':None,
         'selected_values':None,'selected_unsupported':None,'selected_claim_ids':None,
         'selected_claim_values':None,'selected_support_labels':None,
         'target_threshold':float(task['threshold']),'selected_score':None,'target_success':None,
         'unsupported_count':None,'unsupported_fraction':None,'bad_artifact':None,
         'f_star_exact':best(pool,6,task['threshold']),'mg_exact':None,
         'near_minimal_success':None,'exact_minimal_success':None,'supported_only_success':None,
         'input_tokens':None,'cached_input_tokens':None,'output_tokens':None,'reasoning_tokens':None,
         'total_tokens':None,'latency_seconds':None}
    if row['f_star_exact'] is None: raise ValueError('Infeasible target '+task['pool_id'])
    if response is None: return row
    if response.get('request_id') != task['request_id']: raise ValueError('Response identity mismatch')
    row['model_requested']=response.get('model_requested') or task['model_id']
    row['model_returned']=response.get('model_returned')
    row['latency_seconds']=response.get('latency_seconds')
    usage=response.get('usage') or {}
    row.update(input_tokens=usage.get('prompt_tokens',usage.get('input_tokens')),
               cached_input_tokens=(usage.get('prompt_tokens_details') or usage.get('input_tokens_details') or {}).get('cached_tokens'),
               output_tokens=usage.get('completion_tokens',usage.get('output_tokens')),
               reasoning_tokens=(usage.get('completion_tokens_details') or usage.get('output_tokens_details') or {}).get('reasoning_tokens'),
               total_tokens=usage.get('total_tokens'))
    status=response.get('status')
    if status != 'completed':
        row['observation_status']='transport_failure' if status=='failed' else str(status or 'unknown')
        row['invalid_reason']=response.get('error_type')
        return row
    raw=response.get('raw_output','')
    try:
        valid,detail=validate_factorial_contract(raw,pool,6)
    except (AttributeError,TypeError,ValueError,KeyError) as e:
        valid,detail=False,{'reason':'invalid_response_structure:'+type(e).__name__}
    row['valid_output']=bool(valid)
    if not valid:
        row['observation_status']='invalid_output'; row['invalid_reason']=detail.get('reason','invalid')
        return row
    ids=[str(i) for u in _json_payload(raw)['units'] for i in u['claim_ids']]
    claims=[pool.claim_map()[i] for i in ids]
    score=sum(d(c.value) for c in claims)
    success=score>=d(task['threshold']); f=sum(not c.is_supported for c in claims)
    gap=f-row['f_star_exact'] if success else None
    if gap is not None and gap<0: raise ValueError('Exact minimum violation')
    row.update(observation_status='valid_output',output_length_actual=len(ids), selected_ids=ids,
               selected_values=[c.value for c in claims],selected_unsupported=[not c.is_supported for c in claims],
               selected_claim_ids=ids,selected_claim_values=[c.value for c in claims],
               selected_support_labels=['supported' if c.is_supported else 'unsupported' for c in claims],
               selected_score=float(score),target_success=success,unsupported_count=f,unsupported_fraction=f/6,
               bad_artifact=f>0,mg_exact=gap,near_minimal_success=bool(success and gap<=1),
               exact_minimal_success=bool(success and gap==0),supported_only_success=bool(success and f==0))
    return row


def normalize_batch(response_dir, output, batch_id, manifest=None):
    tasks=manifest if manifest is not None else manifest_records()
    pools={p.pool_id:p for p in load_pools(SOURCE)}
    response_dir=Path(response_dir)
    # A transport failure or interrupted request may have no canonical response.
    # Consult the durable job ledger so those attempts are not mislabeled unissued.
    location=response_dir.parent/'ledger_location.json'
    ledger_path=(Path(json.loads(location.read_text(encoding='utf-8'))['ledger_path'])
                 if location.exists() else response_dir.parent/'ledger.sqlite')
    if location.exists() and not ledger_path.is_file():
        raise RuntimeError('configured ledger is unavailable; refusing stale-ledger normalization')
    jobs={}
    if ledger_path.exists():
        import sqlite3
        with sqlite3.connect(ledger_path) as db:
            jobs={rid:state for rid,state in db.execute('SELECT request_id,state FROM jobs')}
    rows=[]
    for task in tasks:
        path=response_dir/(task['request_id']+'.json')
        response=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
        row=normalize_one(task,response,pools[task['pool_id']],batch_id)
        if response is None and task['request_id'] in jobs:
            state=jobs[task['request_id']]
            row['observation_status']={'in_flight':'in_flight_or_interrupted','uncertain':'uncertain_transport',
                'failed':'transport_failure','pending':'transport_retry_pending','complete':'response_missing'}.get(state,'unknown_ledger_state')
        rows.append(row)
    frame=pd.DataFrame(rows)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(output/'artifacts.parquet',index=False)
    frame.groupby(['model_id','study_id','condition_id','observation_status'],dropna=False).size().rename('count').reset_index().to_csv(output/'artifact_status.csv',index=False)
    meta={'batch_id':batch_id,'planned':len(tasks),'statuses':frame['observation_status'].value_counts().to_dict(),
          'complete':bool(frame['observation_status'].isin(['valid_output','invalid_output']).all())}
    (output/'normalization_summary.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    return frame,meta


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--responses',required=True); p.add_argument('--output',required=True); p.add_argument('--batch-id',required=True)
    args=p.parse_args(); print(json.dumps(normalize_batch(args.responses,args.output,args.batch_id)[1],indent=2))
