from pathlib import Path
import hashlib,json
import pyarrow.parquet as pq
root=Path(__file__).resolve().parents[1]
output=root/'data/recovered/prompt_derived_pool_records.jsonl';output.parent.mkdir(parents=True,exist_ok=True)
records=[]
for p in sorted((root/'data/interim').glob('*/*pools.parquet')):
 try: pq.read_table(p); print(p.parent.name,'readable')
 except Exception as e:
  print(p.parent.name,'unreadable',type(e).__name__)
  raw=root/'outputs'/p.parent.name/'raw/raw_model_outputs.jsonl'
  if not raw.exists():continue
  digest=hashlib.sha256(raw.read_bytes()).hexdigest()
  for line in raw.read_text(encoding='utf-8').splitlines():
   x=json.loads(line); candidates=json.JSONDecoder().raw_decode(x['prompt_text'].split('Claim pool:\n',1)[1])[0]
   records.append({'recovery_kind':'derived_from_archived_prompt_not_original_parquet','source_block':p.parent.name,'source_raw_sha256':digest,'artifact_id':x.get('artifact_id'),'pool_id':x.get('pool_id'),'target_n':x.get('target_n'),'archived_prompt_text':x['prompt_text'],'prompt_candidates':candidates})
with output.open('w',encoding='utf-8') as f:
 for x in records:f.write(json.dumps(x,ensure_ascii=False)+'\n')
print('Recovered prompt-derived records:',len(records))

