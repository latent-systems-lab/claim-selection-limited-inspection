"""Recalculate composition and exact random-audit outcomes from historical IDs."""
import json
import math
from collections import defaultdict

from study_common import ROOT, SOURCE, HISTORICAL, best, d, load_pools
from src.llm.parse_outputs import _json_payload, validate_exact_claim_ids
from src.factorial_study.common import exact_random_pass


def main():
    pools={p.pool_id:p for p in load_pools(SOURCE)}
    raw=[json.loads(line) for line in HISTORICAL.read_text(encoding='utf-8').splitlines()]
    rows=defaultdict(list); invalid=[]
    for r in raw:
        p=pools[r['pool_id']]; n=r['target_n']
        valid,detail=validate_exact_claim_ids(r['raw_output'],p,n)
        if not valid:
            invalid.append((r['artifact_id'],detail['reason'])); continue
        payload=_json_payload(r['raw_output'])
        ids=[i for unit in payload.get('units',payload.get('artifact',[])) for i in unit.get('claim_ids',[unit.get('claim_id')])]
        claims=[p.claim_map()[str(i)] for i in ids]
        f=sum(not c.is_supported for c in claims)
        target=sum(d(c.value) for c in claims)>=d(p.threshold_for(n))
        fstar=best(p,n,p.threshold_for(n))
        q=exact_random_pass(n,f,3)
        rows[r['prompt_condition']].append((target,f,(f-fstar) if target else None,(f>0)*q))
    lines=['# Historical reproduction','',f'PASS: {len(raw)} historical FEVEROUS records; {len(pools)} pools; {len(invalid)} invalid by historical exact-ID parser.',
           '', '| Condition | n | Target success | Unsupported count | MG conditional on success | P(B) | P(pass given B), uniform b=3 | P(B and pass), uniform b=3 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for cond,vals in sorted(rows.items()):
        t=sum(x[0] for x in vals)/len(vals); f=sum(x[1] for x in vals)/len(vals)
        mg=sum(x[2] for x in vals if x[2] is not None)/sum(x[2] is not None for x in vals)
        bp=sum(x[3] for x in vals)/len(vals)
        prevalence=sum(x[1]>0 for x in vals)/len(vals)
        conditional=bp/prevalence if prevalence else float('nan')
        lines.append(f'| {cond} | {len(vals)} | {t:.6f} | {f:.6f} | {mg:.6f} | {prevalence:.6f} | {conditional:.6f} | {bp:.6f} |')
    lines += ['', 'MG is a ratio across all successful artifacts; in this balanced study this matches the historical pooled convention. The separately calculated original paired MG contrast can differ because it estimates a different quantity.',
              'UNAVAILABLE in this run: complete verification of the full 1472-output denominator and historical stochastic audit seeds. Earlier local offline outputs cover FEVEROUS and SciFact nano but do not constitute the full requested replay.',
              'Source and generated artifacts are read only; data for this report were recomputed directly from raw selections.']
    output=ROOT.parent/'results/reproduced/historical_reproduction.md'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__': main()
