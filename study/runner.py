"""Manifest execution; live requests are never made without --execute-live."""
import argparse, concurrent.futures, hashlib, json, os, random, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
from run_ledger import Ledger, GROUPS
ROOT=Path(__file__).resolve().parent
HIST=ROOT.parent
REPO=ROOT.parent
MANIFESTS=REPO/'configs/manifests'
PROMPTS=REPO/'prompts'
PREPARATION=REPO/'data/reference/preparation.json'
MANIFEST=MANIFESTS/'requests.jsonl'
SYSTEM='You are an artifact composition agent.'

def digest(b): return hashlib.sha256(b).hexdigest()
def read_manifest():
    data=MANIFEST.read_bytes()
    expected=(MANIFESTS/'requests.sha256').read_text().split()[0]
    if digest(data)!=expected: raise ValueError('manifest hash mismatch')
    rows=[json.loads(line) for line in data.splitlines()]
    if len(rows)!=2720 or len({r['request_id'] for r in rows})!=2720: raise ValueError('manifest identities/count invalid')
    seen={}
    for r in rows:
        p=(REPO/r['prompt_file']).resolve()
        if PROMPTS not in p.parents: raise ValueError('prompt path outside repository prompts')
        if p not in seen: seen[p]=digest(p.read_bytes())
        if seen[p]!=r['prompt_hash']: raise ValueError('prompt hash mismatch')
    schema_expected=(ROOT/'response_schemas.sha256').read_text(encoding='utf-8').split()[0]
    if digest((ROOT/'response_schemas.json').read_bytes())!=schema_expected: raise ValueError('historical schema checksum mismatch')
    return rows,expected

def verify_historical_pool(path=None):
    path=Path(path) if path is not None else HIST/'data/pools/feverous/primary/feverous_pools.parquet'
    expected=json.loads(PREPARATION.read_text(encoding='utf-8'))['historical_pool_sha256']
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    if h.hexdigest()!=expected: raise ValueError('historical pool source hash mismatch')
    return expected

def atomic_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.response-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False,sort_keys=True); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def now(): return datetime.now(timezone.utc).isoformat()

def requested_name(model, snapshot):
    return 'gpt-5.4-nano-2026-03-17' if model=='gpt-5.4-nano' and snapshot else model

def historical_schema(pool_id):
    if not hasattr(historical_schema,'cache'):
        historical_schema.cache=json.loads((ROOT/'response_schemas.json').read_text(encoding='utf-8'))
    return historical_schema.cache[pool_id]

def request_spec(row, requested):
    return {'model':requested,'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':(REPO/row['prompt_file']).read_text(encoding='utf-8')}], 'response_format':historical_schema(row['pool_id']),'reasoning_effort':'low','max_completion_tokens':4096}

def reservation_bound(row, requested, floor):
    payload=request_spec(row,requested)
    # UTF-8 bytes bound BPE byte tokens; extra 2048 covers protocol framing.
    return max(floor, len(json.dumps(payload,ensure_ascii=True).encode('utf-8')) + 2048 + 4096)

class LiveProvider:
    def __init__(self):
        from openai import OpenAI
        self.client=OpenAI(max_retries=0)
    def request(self,row,model):
        start=time.monotonic()
        response=self.client.chat.completions.create(**request_spec(row,model))
        usage=response.usage.model_dump() if response.usage else None
        return {'raw_output':response.choices[0].message.content or '', 'model_returned':response.model,'usage':usage,'latency_seconds':time.monotonic()-start,'provider_response':response.model_dump()}

def fingerprint(manifest_hash, snapshot, bound, max_attempts):
    return digest(json.dumps({'manifest':manifest_hash,'snapshot':snapshot,'bound':bound,'max_attempts':max_attempts,'reasoning_effort':'low','max_completion_tokens':4096,'system':SYSTEM,'schemas_hash':digest((ROOT/'response_schemas.json').read_bytes()),'historical_pool_sha256':json.loads(PREPARATION.read_text(encoding='utf-8'))['historical_pool_sha256'],'runner_hash':digest(Path(__file__).read_bytes()),'ledger_hash':digest((ROOT/'run_ledger.py').read_bytes())},sort_keys=True).encode())

def execute(rows, manifest_hash, output, ledger, provider, snapshot=False, bound=12000, max_attempts=2, concurrency=4, max_requests=None):
    fp=fingerprint(manifest_hash,snapshot,bound,max_attempts)
    ledger.configuration(fp)
    out=Path(output); results=out/'responses'; results.mkdir(parents=True,exist_ok=True)
    # A durable result can settle a crash that occurred after the atomic cache write.
    with ledger.db() as d:
        pending=d.execute("SELECT request_id,attempt FROM jobs WHERE state='in_flight'").fetchall()
    for rid,attempt in pending:
        path=results/(rid+'.json')
        if path.exists():
            record=json.loads(path.read_text(encoding='utf-8'))
            if record.get('status')=='completed' and record.get('attempt')==attempt:
                ledger.finish(rid,attempt,'complete',record.get('usage'))
    counts={'completed':0,'failed':0,'budget_exhausted':False,'dispatched':0,'blocked_uncertain':False}
    halted_models=set(); inflight={}; next_index=0
    def work(row,attempt):
        model=requested_name(row['model_id'],snapshot)
        started=time.monotonic()
        spec=request_spec(row,model)
        spec_hash=digest(json.dumps(spec,ensure_ascii=False,sort_keys=True).encode('utf-8'))
        atomic_json(out/'request_specs'/f"{row['request_id']}.json",spec)
        try:
            value=provider.request(row,model)
        except Exception as exc:
            usage=getattr(exc,'usage',None)
            name=type(exc).__name__
            retryable=(getattr(exc,'status_code',None) in (429,500,502,503,504) or
                       name in ('APIConnectionError','APITimeoutError','ConnectTimeout','ReadTimeout','TimeoutError','ConnectionError'))
            headers=getattr(getattr(exc,'response',None),'headers',{}) or {}
            hint=headers.get('retry-after',0)
            try: delay=max(0.,float(hint))
            except (TypeError,ValueError):
                try:
                    from email.utils import parsedate_to_datetime
                    delay=max(0.,parsedate_to_datetime(str(hint)).timestamp()-time.time())
                except (TypeError,ValueError,OverflowError): delay=0.
            exceeds_retry_limit=delay>120
            if exceeds_retry_limit: retryable=False
            charged,reserved=ledger.finish(row['request_id'],attempt,'pending' if retryable and attempt<max_attempts else 'failed',usage)
            record={'request_id':row['request_id'],'model_requested':model,'model_returned':None,'raw_output':None,'usage':usage,'timestamp':now(),'latency_seconds':time.monotonic()-started,'status':'failed','attempt':attempt,'request_spec_sha256':spec_hash,'error_type':name,'retryable':retryable,'retry_after_seconds':delay,'retry_after_exceeds_limit':exceeds_retry_limit}
            atomic_json(out/'attempts'/f"{row['request_id']}-{attempt}.json",record)
            if retryable and attempt<max_attempts:
                time.sleep(min(max(delay, 2 ** (attempt-1) + random.random()),120))
                return 'retry',model,charged,reserved
            atomic_json(results/(row['request_id']+'.json'),record)
            if charged is None: return 'uncertain',model,charged,reserved
            return 'failed',model,charged,reserved
        record={'request_id':row['request_id'],'model_requested':model,'model_returned':value.get('model_returned'),'raw_output':value.get('raw_output',''),'usage':value.get('usage'),'timestamp':now(),'latency_seconds':value.get('latency_seconds',time.monotonic()-started),'status':'completed','attempt':attempt,'request_spec_sha256':spec_hash,'provider_response':value.get('provider_response')}
        # Do not settle on local I/O error: an in-flight reservation remains for recovery.
        atomic_json(results/(row['request_id']+'.json'),record)
        charged,reserved=ledger.finish(row['request_id'],attempt,'complete',record['usage'])
        return 'complete',model,charged,reserved
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        # Never submit more than the active concurrency; budget and job claim precede dispatch.
        # Preserve frozen random order within each model while prioritizing nano over mini;
        # interleave flagship so its independent allowance can run concurrently.
        nano=[r for r in rows if r['model_id']=='gpt-5.4-nano']
        mini=[r for r in rows if r['model_id']=='gpt-5.4-mini']
        flagship=iter(r for r in rows if r['model_id']=='gpt-5.4')
        queue=[]
        for i,row in enumerate(nano+mini):
            queue.append(row)
            if i%8==0:
                x=next(flagship,None)
                if x is not None: queue.append(x)
        queue.extend(flagship)
        while queue or inflight:
            while queue and len(inflight)<concurrency and (max_requests is None or counts['dispatched']<max_requests):
                row=queue.pop(0)
                if row['model_id'] in halted_models: continue
                claim=ledger.reserve(row['request_id'],fp,row['model_id'],reservation_bound(row,requested_name(row['model_id'],snapshot),bound),max_attempts)
                if claim=='skip': continue
                if claim=='budget':
                    if inflight:
                        queue.insert(0,row)
                        break
                    counts['budget_exhausted']=True; halted_models.add(row['model_id']); continue
                counts['dispatched']+=1
                fut=ex.submit(work,row,claim); inflight[fut]=row
            if not inflight: break
            done,_=concurrent.futures.wait(inflight,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                row=inflight.pop(f); state,model,charged,reserved=f.result()
                if state=='complete': counts['completed']+=1
                elif state=='retry': queue.append(row)
                else:
                    counts['failed']+=1
                    if state=='uncertain': counts['blocked_uncertain']=True; halted_models.add(row['model_id'])
                    # Authentication, access and model errors isolate this model queue.
                    if state=='failed': halted_models.add(row['model_id'])
                if charged is not None and charged>reserved: halted_models.add(row['model_id']); counts['budget_exhausted']=True
    atomic_json(out/'last_run.json',{'timestamp':now(),**counts,'ledger':ledger.status()})
    return counts

def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['preflight','run','status','models','reconcile'])
    p.add_argument('--output',default=str(ROOT.parent/'results/api_replication')); p.add_argument('--model',choices=list(GROUPS)); p.add_argument('--study',choices=['A','D']); p.add_argument('--nano-snapshot',action='store_true'); p.add_argument('--execute-live',action='store_true'); p.add_argument('--cycle'); p.add_argument('--verify-cycle',action='store_true'); p.add_argument('--remaining-shared',type=int); p.add_argument('--remaining-flagship',type=int); p.add_argument('--reservation',type=int,default=12000); p.add_argument('--concurrency',type=int,default=4); p.add_argument('--max-attempts',type=int,default=2); p.add_argument('--max-requests',type=int); p.add_argument('--request-id'); p.add_argument('--attempt',type=int); p.add_argument('--verified-tokens',type=int); p.add_argument('--verified-completed',action='store_true'); p.add_argument('--verify-consumption',action='store_true')
    a=p.parse_args(); rows,mhash=read_manifest(); out=Path(a.output)
    if a.concurrency<1 or a.concurrency>64 or a.max_attempts<1 or a.max_attempts>5: p.error('invalid concurrency or retry limit')
    if a.command=='preflight':
        pool_hash=verify_historical_pool()
        print(json.dumps({'manifest_sha256':mhash,'historical_pool_sha256':pool_hash,'requests':len(rows),'live_inference':False,'snapshot':'runtime model access must be verified'},indent=2)); return
    if a.command=='models':
        from openai import OpenAI
        client=OpenAI(max_retries=0)
        for model in ['gpt-5.4-nano','gpt-5.4-nano-2026-03-17','gpt-5.4-mini','gpt-5.4']:
            try: print(model,client.models.retrieve(model).id)
            except Exception as e: print(model,type(e).__name__)
        return
    repo = ROOT.parent
    archived = [repo/'data/responses', repo/'data/pools', MANIFESTS, PROMPTS, repo/'configs/request_specs']
    if a.command == 'run' and any(out.resolve().is_relative_to(path.resolve()) for path in archived):
        p.error('Archived research inputs are read-only; choose a fresh --output directory')
    location=out/'ledger_location.json'
    ledger_path=Path(json.loads(location.read_text(encoding='utf-8'))['ledger_path']) if location.exists() else out/'ledger.sqlite'
    if location.exists() and not ledger_path.is_file(): raise RuntimeError('configured ledger is unavailable; refusing to create a replacement')
    ledger=Ledger(ledger_path)
    if a.command=='status': print(json.dumps(ledger.status(),indent=2)); return
    if a.command=='reconcile':
        if not a.verify_consumption or a.request_id is None or a.attempt is None or a.verified_tokens is None: p.error('reconcile requires --verify-consumption, --request-id, --attempt and --verified-tokens')
        ledger.reconcile(a.request_id,a.attempt,a.verified_tokens,a.verified_completed); print('Reconciled verified consumption'); return
    if not a.execute_live: p.error('live inference requires --execute-live')
    verify_historical_pool()
    if not a.cycle or a.remaining_shared is None or a.remaining_flagship is None: p.error('cycle and verified remaining allowances required')
    ledger.cycle('nano_mini',a.cycle,a.remaining_shared,a.verify_cycle)
    ledger.cycle('flagship',a.cycle,a.remaining_flagship,a.verify_cycle)
    rows=[r for r in rows if (not a.model or r['model_id']==a.model) and (not a.study or r['study_id']==a.study)]
    result=execute(rows,mhash,out,ledger,LiveProvider(),a.nano_snapshot,a.reservation,a.max_attempts,a.concurrency,a.max_requests)
    print(json.dumps(result,indent=2)); sys.exit(2 if result['budget_exhausted'] or result['blocked_uncertain'] else 0)
if __name__=='__main__': main()
