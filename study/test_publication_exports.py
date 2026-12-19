import pandas as pd
import pytest
from publication_exports import export, TABLES


def test_exports_and_incomplete_guard(tmp_path):
    a=pd.DataFrame([{'model_id':'gpt-5.4-nano','study_id':'A','target_regime':'original',
        'condition_id':'goal_baseline','pool_id':'p1','valid_output':True,'observation_status':'valid_output',
        'batch_id':'synthetic','unsupported_count':1,'unsupported_fraction':1/6,'bad_artifact':True,
        'target_success':True,'mg_exact':0,'near_minimal_success':True,'exact_minimal_success':True,
        'supported_only_success':False,'input_tokens':100,'cached_input_tokens':0,'output_tokens':20,
        'reasoning_tokens':2,'total_tokens':120,'selected_values':[1,1,2,2,3,3],
        'selected_unsupported':[False,False,True,False,True,False]}])
    b=pd.DataFrame([{'model_id':'gpt-5.4-nano','target_regime':'original','condition_id':'goal_baseline',
                     'pool_id':'p1','policy':'uniform','budget':3,'noise_type':'none','noise':0,'pass_probability':.5,
                     'kendall':.9,'spearman':.9,'top_overlap':.9,
                     'bad_artifact':True,'target_success':True,'unsupported_count':1}])
    s=pd.DataFrame([{'model_id':'gpt-5.4-nano','target_regime':'original','metric':'unsupported_count','contrast':'combined','estimate':.3}])
    r=pd.DataFrame([{'pool_id':'p1','scope':'candidate_pool','auc':.6,'mean_supported':2,'mean_unsupported':3,'point_biserial':.3}])
    a.to_parquet(tmp_path/'a.parquet'); b.to_parquet(tmp_path/'b.parquet'); s.to_csv(tmp_path/'s.csv',index=False); r.to_csv(tmp_path/'r.csv',index=False)
    args=[tmp_path/'a.parquet',tmp_path/'b.parquet',tmp_path/'s.csv',tmp_path/'r.csv',tmp_path/'exports']
    result=export(*args)
    assert result['scope']=='synthetic'
    for table in TABLES:
        for ext in ('.csv','.md','.tex'): assert (tmp_path/'exports'/(table+ext)).exists()
    for letter in 'ABCDEFG':
        for ext in ('pdf','png','svg'):
            assert list((tmp_path/'exports').glob(f'figure_{letter}_*.{ext}'))
    assert '<text' in next((tmp_path/'exports').glob('figure_A_*.svg')).read_text(encoding='utf-8')
    a.loc[0,'observation_status']='not_issued';a.to_parquet(tmp_path/'a.parquet')
    with pytest.raises(ValueError,match='incomplete'): export(*args)
