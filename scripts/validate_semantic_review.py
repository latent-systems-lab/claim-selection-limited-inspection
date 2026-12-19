"""Recount archived judgments; never regenerate or adjudicate assessments."""
import json
from pathlib import Path
import pandas as pd


def validate(root, output):
    source = root / 'data/annotations/semantic_fidelity/unit_assessments.csv'
    frame = pd.read_csv(source)
    expected = {'meaning_preserved':67, 'incomplete_or_truncated':112, 'meaning_changed':4, 'uncertain':53}
    assert len(frame) == 236 and frame.review_index.nunique() == 236
    assert frame.request_id.nunique() == 142
    assert frame.category.value_counts().to_dict() == expected
    assert frame[['source_text','generated_text','reason']].notna().all().all()
    flags = pd.read_csv(root / 'results/reproduced/study_run/outputs/methodology_validation/wording_quality_flags.csv')
    merged = frame.merge(flags[['request_id','model_id','target_regime','condition_id']], on='request_id',
                         how='left', validate='many_to_one', suffixes=('_review','_normalized'), indicator=True)
    assert merged['_merge'].eq('both').all()
    assert merged.model.eq(merged.model_id).all()
    for name in ('target_regime','condition_id'):
        assert merged[name+'_review'].eq(merged[name+'_normalized']).all()
    result = dict(reviewed_units=236, unique_responses=142, counts=expected,
                  metadata_matches=236,
                  scope='Recount and metadata joins only; archived judgments are not independently validated.')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'semantic_review_validation.json').write_text(json.dumps(result, indent=2)+'\n')
    frame.groupby(['model','category']).size().rename('units').reset_index().to_csv(output/'semantic_review_counts.csv',index=False)
    print(json.dumps(result, indent=2))
