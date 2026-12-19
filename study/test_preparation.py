"""Offline checks; no provider imports or network calls."""
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from study_common import AUDIT, GUIDANCE, CELLS, ROOT, SOURCE, best, d, file_digest, load_pools


@pytest.fixture(scope='module')
def manifest():
    return [json.loads(x) for x in (ROOT.parent/'configs/manifests/requests.jsonl').read_text(encoding='utf-8').splitlines()]


def test_counts_and_identity(manifest):
    assert len(manifest)==2720
    assert len({x['request_id'] for x in manifest})==2720
    assert Counter((x['model_id'],x['study_id']) for x in manifest)=={
        ('gpt-5.4-nano','A'):640,('gpt-5.4-nano','D'):640,
        ('gpt-5.4-mini','A'):640,('gpt-5.4-mini','D'):640,
        ('gpt-5.4','A'):80,('gpt-5.4','D'):80}
    assert file_digest(ROOT.parent/'configs/manifests/requests.jsonl') == (ROOT.parent/'configs/manifests/requests.sha256').read_text().split()[0]


def test_prompt_manipulations_and_cross_regime(manifest):
    blocks=defaultdict(dict)
    cache={}
    def prompt(r):
        path=r['prompt_file']
        if path not in cache:
            cache[path]=(ROOT.parent/path).read_text(encoding='utf-8')
        return cache[path]
    for r in manifest:
        text=prompt(r)
        assert hashlib.sha256(text.encode()).hexdigest()==r['prompt_hash']
        assert (AUDIT in text)==bool(r['audit_factor'])
        assert (GUIDANCE in text)==bool(r['risk_factor'])
        assert 'f_star' not in text and 'f*' not in text and 'replacement_gain' not in text
        assert 'supported_feasible' not in text
        normalized=text.replace(AUDIT,'').replace(GUIDANCE,'')
        key=(r['model_id'],r['pool_id'],r['target_regime'],r['prompt_variant'],r['randomization_stream'])
        blocks[key][r['condition_id']]=normalized
    for block in blocks.values():
        assert len(set(block.values()))==1
        assert set(block) in (set(CELLS), {'goal_baseline','combined'})
    pairs=defaultdict(dict)
    for r in manifest:
        key=(r['model_id'],r['pool_id'],r['prompt_variant'],r['randomization_stream'],r['condition_id'])
        text=prompt(r)
        threshold=f"{float(r['threshold']):.6f}"
        assert text.count(threshold)==1
        pairs[key][r['target_regime']]=text.replace(threshold,'<THRESHOLD>',1)
    assert all(len(p)==2 and len(set(p.values()))==1 for p in pairs.values())


def test_exact_minimum_against_brute_force():
    pools=load_pools(SOURCE)
    for p in pools[:3]:
        chosen=p.model_copy(deep=True)
        chosen.claims=chosen.claims[:10]
        for n in (2,3):
            for threshold in (2,4,6,8):
                outcomes=[sum(not c.is_supported for c in seq) for seq in itertools.combinations(chosen.claims,n)
                          if sum(d(c.value) for c in seq)>=d(threshold)]
                assert best(chosen,n,threshold)==(min(outcomes) if outcomes else None)


def test_historical_hash_unchanged():
    prep=json.loads((ROOT.parent/'data/reference/preparation.json').read_text())
    assert file_digest(SOURCE)==prep['historical_pool_sha256']
