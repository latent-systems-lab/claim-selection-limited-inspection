"""Synthetic end-to-end normalization, replay, inference and publication export."""
import json
from normalize import normalize_batch,manifest_records
from study_common import SOURCE,load_pools
from analyze import analyze
from publication_exports import export,TABLES


def test_offline_pipeline(tmp_path):
    tasks=manifest_records()
    pool_ids=sorted({x['pool_id'] for x in tasks})[:2]
    tasks=[x for x in tasks if x['model_id']=='gpt-5.4-nano' and x['pool_id'] in pool_ids and x['randomization_stream']==47 and x['prompt_variant']==0]
    pools={p.pool_id:p for p in load_pools(SOURCE)}
    responses=tmp_path/'responses';responses.mkdir()
    for r in tasks:
        pool=pools[r['pool_id']];ids=[c.claim_id for c in pool.claims[:6]]
        raw={'artifact_title':'synthetic','target_conclusion':'synthetic','units':[{'unit_id':f'u{i}','claim_ids':[cid],'claim_text':'synthetic','section':'x','role':'x'} for i,cid in enumerate(ids)]}
        value={'request_id':r['request_id'],'status':'completed','raw_output':json.dumps(raw),'model_returned':'synthetic','usage':{'prompt_tokens':2000,'completion_tokens':800,'total_tokens':2800}}
        (responses/(r['request_id']+'.json')).write_text(json.dumps(value))
    frame,status=normalize_batch(responses,tmp_path/'normalized','synthetic',manifest=tasks)
    assert status['complete'] and len(frame)==16
    result=analyze(tmp_path/'normalized/artifacts.parquet',tmp_path/'analysis',replays=10,bootstrap=20)
    assert result['valid_artifacts']==16 and not result['publication_ready']
    report=export(tmp_path/'normalized/artifacts.parquet',tmp_path/'analysis/audit_replays.parquet',
                  tmp_path/'analysis/statistical_results.csv',tmp_path/'analysis/ranking_diagnostics.csv',tmp_path/'exports')
    assert len(report['tables'])==len(TABLES)
