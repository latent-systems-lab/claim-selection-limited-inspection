"""Read and validate the distinct historical response blocks."""
import json, hashlib
from collections import Counter
from pathlib import Path
from study_common import ROOT, REPO, load_pools
from src.llm.parse_outputs import validate_exact_claim_ids

BLOCKS=['feverous_primary','scifact_nano','feverous_scaling',
        'feverous_secondary_model','feverous_full_model',
        'feverous_gemini_flash','scifact_full_model_matched']

def main():
    report=['\n## Full source-block audit (independent exact-ID validation)','',
            '| Source block | Records | Valid | Invalid | Raw SHA-256 |', '|---|---:|---:|---:|---|']
    total=valid_total=unavailable=0; invalid=[]; unique=set()
    for block in BLOCKS:
        print('Checking',block,flush=True)
        raw=historical_response(REPO,block)
        ds=historical_pool(REPO,block)
        records=[json.loads(line) for line in raw.read_text(encoding='utf-8').splitlines()]
        try:
            pools={x.pool_id:x for x in load_pools(ds)}
        except Exception as exc:
            # Recover pool membership from the exact immutable prompt recorded
            # with each response; do not pretend this repairs the source pool.
            from src.llm.parse_outputs import _json_payload
            valid=0; failed=[]; recovered=0
            for r in records:
                try:
                    candidates=json.JSONDecoder().raw_decode(r['prompt_text'].split('Claim pool:\n',1)[1])[0]
                    ids={str(c['claim_id']) for c in candidates}
                    payload=_json_payload(r['raw_output'])
                    selected=[str(i) for u in payload.get('units',payload.get('artifact',[])) for i in u.get('claim_ids',[u.get('claim_id')])]
                    ok=len(selected)==r['target_n'] and len(set(selected))==len(selected) and set(selected)<=ids
                    recovered+=1;valid+=int(ok)
                    if not ok: failed.append((block,r['artifact_id'],'exact-id check'))
                except (KeyError,ValueError,TypeError,IndexError,AttributeError):
                    pass
            missing=len(records)-recovered
            total+=len(records);valid_total+=valid;unavailable+=missing;invalid.extend(failed)
            report.append(f"| `{block}` (prompt-recovered) | {len(records)} | {valid} | {len(failed)} | `{hashlib.sha256(raw.read_bytes()).hexdigest()}` |")
            report.append(f"\nPool parquet unavailable ({type(exc).__name__}); candidate IDs recovered from archived exact prompts for {recovered}/{len(records)}. This uses a separate exact-ID check, not the historical parser or an independently verified pool.\n")
            continue
        valid=0
        for r in records:
            ok,detail=validate_exact_claim_ids(r['raw_output'],pools[r['pool_id']],r['target_n'])
            valid+=int(ok)
            if not ok: invalid.append((block,r['artifact_id'],detail.get('reason')))
            unique.add((block,r['artifact_id']))
        total+=len(records);valid_total+=valid
        report.append(f"| `{block}` | {len(records)} | {valid} | {len(records)-valid} | `{hashlib.sha256(raw.read_bytes()).hexdigest()}` |")
    report.extend(['',f'Independent parser result: {total} records, {valid_total} valid, {total-valid_total-unavailable} invalid, {unavailable} unavailable for validation. Distinct validated-block/artifact keys: {len(unique)}.',
                   'Invalid records among validated blocks: '+(str(invalid) if invalid else 'none'),
                   'The aggregate is a source inventory and independent parser check; exact historical stochastic-policy replay requires original seed and aggregation provenance. The FEVEROUS primary table above is an exact deterministic recomputation; this count is not evidence that every published historical stochastic policy result was reproduced.',
                   'Conditional P(pass | B) and joint P(B and pass) have different denominators. For uniform inspection, conditional = joint / P(B) when P(B)>0.'])
    path=ROOT.parent/'results/reproduced/historical_reproduction.md'; path.parent.mkdir(parents=True,exist_ok=True); existing=path.read_text(encoding='utf-8').split('\n## Full source-block audit')[0] if path.exists() else '# Historical source-block audit\n'
    existing=existing.replace('UNAVAILABLE in this run: complete verification of the full 1472-output denominator and historical stochastic audit seeds. Earlier local offline outputs cover FEVEROUS and SciFact nano but do not constitute the full requested replay.','Historical stochastic audit seeds and aggregation provenance remain incompletely verified. Full response counts and independent validity checks are reported below.')
    path.write_text(existing+'\n'.join(report)+'\n',encoding='utf-8')
    print('\n'.join(report))

if __name__=='__main__':main()
