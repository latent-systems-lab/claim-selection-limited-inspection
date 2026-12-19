"""Small offline integrity checks and machine-readable audit consolidation."""
import json
import difflib
import numpy as np
import pandas as pd
from methodology_validation import ROOT, OUT, SOURCE

stats=pd.read_csv(ROOT/'outputs/live/analysis/statistical_results.csv')
families=[]
primary=stats[stats.family.str.startswith('primary_factorial')]
families.extend((str(key),g) for key,g in primary.groupby('family'))
inspection=stats[stats.family.eq('inspection_b3')]
families.extend((str(key),g) for key,g in inspection.groupby(['model_id','target_regime','condition_id']))
for name,g in families:
    raw=g.p_signflip.fillna(1).to_numpy()
    order=np.argsort(raw,kind='stable')
    adjusted=np.empty(len(g)); adjusted[order]=np.minimum(1,np.maximum.accumulate(raw[order]*np.arange(len(g),0,-1)))
    known=g.p_signflip.notna().to_numpy()
    assert np.allclose(adjusted[known],g.p_holm.to_numpy()[known],atol=1e-12)
    assert g.loc[~known,'p_holm'].isna().all()

changed=pd.read_csv(OUT/'wording_differences_not_semantic_judgments.csv',escapechar='\\')
pools=pd.read_parquet(SOURCE)
labels={(r.pool_id,c['claim_id']):c['label'] for r in pools.itertuples() for c in json.loads(r.claims)}
changed['source_label']=[labels[p,c] for p,c in zip(changed.pool,changed.claim_id)]
changed['character_similarity']=[difflib.SequenceMatcher(None,a,b).ratio() for a,b in zip(changed.source_text,changed.generated_text)]
changed['contains_control_characters']=[any(ord(c)<32 and c not in '\t\r\n' for c in s)
                                        for s in changed.generated_text]
changed.sort_values('character_similarity').to_json(OUT/'wording_differences_review.json',orient='records',indent=2,force_ascii=False)
artifacts=pd.read_parquet(ROOT/'outputs/live/normalized/artifacts.parquet')
counts=artifacts[artifacts.valid_output.eq(True)].groupby('model_id').size().mul(6)
fidelity=changed.groupby('model').agg(changed_units=('claim_id','size'),affected_artifacts=('request_id','nunique'))
fidelity['all_valid_units']=counts
fidelity['changed_fraction']=fidelity.changed_units/fidelity.all_valid_units
fidelity.to_csv(OUT/'wording_fidelity_by_model.csv')

replay=pd.read_parquet(ROOT/'outputs/live/analysis/audit_replays.parquet',columns=['number_replays'])
assert set(replay.number_replays)=={0,10000}
result=dict(holm_families_independently_verified=len(families),holm_rows_verified=sum(len(g) for _,g in families),
            stochastic_replay_counts_verified=True,missing_signflip_p_values=int(stats.p_signflip.isna().sum()),
            missing_confidence_intervals=int(stats.ci_low.isna().sum()),wording_affected_artifacts=int(changed.request_id.nunique()),
            wording_difference_source_labels=changed.source_label.value_counts().to_dict(),llm_inference_requests=0)
controls=changed[changed.contains_control_characters]
result.update(control_character_units=len(controls),control_character_artifacts=controls.request_id.nunique(),
              control_character_units_by_model=controls.model.value_counts().to_dict())
flags=artifacts[['request_id','model_id','target_regime','condition_id','valid_output']].copy()
flags['wording_differs_after_whitespace_normalization']=flags.request_id.isin(changed.request_id)
flags['generated_text_contains_control_character']=flags.request_id.isin(controls.request_id)
for col in ['wording_differs_after_whitespace_normalization','generated_text_contains_control_character']:
    flags[col]=flags[col].astype('boolean').mask(~flags.valid_output.eq(True),pd.NA)
flags.to_csv(OUT/'wording_quality_flags.csv',index=False)
(OUT/'final_integrity_checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
print(fidelity.to_string())
print(changed.sort_values('character_similarity')[['request_id','source_label','source_text','generated_text']].head(3).to_json(orient='records',force_ascii=False,indent=2))
