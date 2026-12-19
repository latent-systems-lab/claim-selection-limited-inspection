import json
from runner import historical_schema
from study_common import load_pools,SOURCE
from src.llm.providers import OpenAICompatibleProvider

def test_frozen_schemas_match_historical_provider():
    pools=load_pools(SOURCE)
    assert len(pools)==40
    for pool in pools:
        assert historical_schema(pool.pool_id)==OpenAICompatibleProvider._response_format(pool,6,True)
