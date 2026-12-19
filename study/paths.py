"""Map preserved historical cohort identifiers to neutral physical paths."""
from pathlib import Path

HISTORICAL_COHORTS = {
    'feverous_primary': 'feverous/primary',
    'feverous_scaling': 'feverous/scaling',
    'feverous_gemini_flash': 'feverous/gemini_flash',
    'feverous_full_model': 'feverous/full_model',
    'feverous_secondary_model': 'feverous/secondary_model',
    'scifact_full_model_matched': 'scifact/full_model_matched',
    'scifact_nano': 'scifact/nano',
}

def historical_response(repo: Path, block: str) -> Path:
    return repo / 'data/responses/historical' / HISTORICAL_COHORTS[block] / 'raw/raw_model_outputs.jsonl'

def historical_pool(repo: Path, block: str) -> Path:
    filename = 'scifact_pools.parquet' if 'scifact' in block else 'feverous_pools.parquet'
    return repo / 'data/pools' / HISTORICAL_COHORTS[block] / filename
