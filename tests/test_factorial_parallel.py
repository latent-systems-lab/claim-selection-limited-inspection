"""Concurrency and money-ledger tests with fake providers only; no API calls."""
import collections
import json
import threading
import time
from types import SimpleNamespace

import pytest
import yaml

from src.llm.providers import DummyProvider
from src.factorial_study.generation import (BudgetExceeded, RequestPacer, input_token_bound,
                                        retry_policy, run_generation)
from src.factorial_study.prompts import make_schedule
from test_factorial_study import pool, settings, write_pools


def setup(tmp_path, concurrency=4):
    cfg = settings(tmp_path)
    cfg['factorial'].update(pool_count=1, variants=[0], streams=[47])
    cfg['generation']['concurrency'] = concurrency
    p = pool()
    return cfg, p, make_schedule([p], cfg['factorial'])


def valid(task, p):
    return DummyProvider().generate(task['prompt'], p, 'goal_directed', task['target_n'], task['seed']), {
        'api_called': False, 'usage': {'total_tokens': 7}, 'provider': 'fixture'}


def test_parallel_overlap_single_writer_and_resume(tmp_path):
    cfg, p, tasks = setup(tmp_path)
    barrier = threading.Barrier(4, timeout=8)
    lock = threading.Lock()
    active = 0
    peak = 0
    calls = []
    class Fake:
        def generate(self, task, p):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                calls.append(task['task_id'])
            barrier.wait()
            time.sleep(0.005)
            with lock:
                active -= 1
            return valid(task, p)
    report = run_generation(tasks, {'p1': p}, cfg, tmp_path / 'run', 'fixture', Fake())
    assert report['complete'] and peak == 4
    assert len(set(calls)) == 4 and report['reserved_requests'] == 4
    rows = [json.loads(x) for x in (tmp_path / 'run/factorial_raw_outputs.jsonl').read_text().splitlines()]
    assert len(rows) == len({r['task_id'] for r in rows}) == 4
    state = json.loads((tmp_path / 'run/generation_state.json').read_text())
    assert not state['in_flight'] and state['actual_total_tokens_reported'] == 28
    class Forbidden:
        def generate(self, *args):
            raise AssertionError('Completed task was charged again')
    resumed = run_generation(tasks, {'p1': p}, cfg, tmp_path / 'run', 'fixture', Forbidden())
    assert resumed['reserved_requests'] == 4 and resumed['complete']


@pytest.mark.parametrize('cap', ['requests', 'tokens'])
def test_shared_budget_cannot_be_overspent_by_workers(tmp_path, cap):
    cfg, p, tasks = setup(tmp_path)
    if cap == 'requests':
        cfg['generation']['max_requests'] = 2
    else:
        cfg['generation']['max_total_tokens_upper_bound'] = 2 * (
            input_token_bound(tasks[0]['prompt']) + cfg['generation']['max_completion_tokens'])
        # All four prompt lengths differ; use identical text to make the fixture exact.
        for t in tasks:
            t['prompt'] = tasks[0]['prompt']
    calls = []
    class Fake:
        def generate(self, task, p):
            calls.append(task['task_id'])
            time.sleep(0.005)
            return valid(task, p)
    with pytest.raises(BudgetExceeded):
        run_generation(tasks, {'p1': p}, cfg, tmp_path / 'run', 'fixture', Fake())
    state = json.loads((tmp_path / 'run/generation_state.json').read_text())
    assert len(calls) == state['attempts_reserved'] == 2
    assert not state['in_flight'] and len(state['completed']) == 2
    assert state['stopped_reason'] == 'budget_exhausted'


def test_shared_pacing_and_retry_after():
    pacer = RequestPacer({'requests_per_minute': 60, 'tokens_per_minute': 600})
    pacer.consume(100, 100)
    assert pacer.delay(100) == 10
    assert pacer.delay(109) == 1
    pacer.cooldown_until = 125
    assert pacer.delay(110) == 15
    exc = RuntimeError('fixture secret body must not be logged')
    exc.status_code = 429
    exc.response = SimpleNamespace(headers={'Retry-After': '3'})
    retry, fatal, delay = retry_policy(exc, 1, {})
    assert retry and not fatal and 3 <= delay <= 3.25
    retry, fatal, delay = retry_policy(exc, 1, {'max_retry_delay_seconds': 1})
    assert not retry and fatal and delay >= 3
    exc.code = 'insufficient_quota'
    assert retry_policy(exc, 1, {})[:2] == (False, True)


def test_transient_retry_counted_globally_and_redacted(tmp_path, monkeypatch):
    cfg, p, tasks = setup(tmp_path, concurrency=2)
    cfg['generation']['retry_backoff_seconds'] = 0
    monkeypatch.setattr('src.factorial_study.generation.random.uniform', lambda *a: 0)
    calls = collections.Counter()
    lock = threading.Lock()
    class Fake:
        def generate(self, task, p):
            with lock:
                calls[task['task_id']] += 1
                count = calls[task['task_id']]
            if task['task_id'] == tasks[0]['task_id'] and count == 1:
                exc = RuntimeError('DO_NOT_LOG_THIS_SECRET')
                exc.status_code = 429
                exc.response = SimpleNamespace(headers={'retry-after': '0'})
                raise exc
            return valid(task, p)
    report = run_generation(tasks, {'p1': p}, cfg, tmp_path / 'run', 'fixture', Fake())
    assert report['complete'] and report['reserved_requests'] == 5
    assert max(calls.values()) == 2
    attempts = (tmp_path / 'run/generation_attempts.jsonl').read_text()
    assert 'DO_NOT_LOG_THIS_SECRET' not in attempts
    assert len(attempts.splitlines()) == 5


def test_auth_failure_halts_new_dispatch(tmp_path):
    cfg, p, tasks = setup(tmp_path, concurrency=2)
    calls = []
    class Fake:
        def generate(self, task, p):
            calls.append(task['task_id'])
            exc = RuntimeError('NEVER_LOG_CREDENTIAL')
            exc.status_code = 401
            raise exc
    report = run_generation(tasks, {'p1': p}, cfg, tmp_path / 'run', 'fixture', Fake())
    assert not report['complete']
    assert len(calls) <= 2 and report['reserved_requests'] == len(calls)
    assert report['stopped_reason'] == 'provider_error_requires_attention'
    assert 'NEVER_LOG_CREDENTIAL' not in (tmp_path / 'run/generation_attempts.jsonl').read_text()


def test_uncertain_parallel_requests_refuse_resume(tmp_path):
    cfg, p, tasks = setup(tmp_path)
    run_generation(tasks, {'p1': p}, cfg, tmp_path / 'run', 'fixture')
    path = tmp_path / 'run/generation_state.json'
    state = json.loads(path.read_text())
    state['in_flight'] = {'uncertain-task': {'attempt': 1}}
    path.write_text(json.dumps(state))
    with pytest.raises(RuntimeError, match='uncertain'):
        run_generation(tasks, {'p1': p}, cfg, tmp_path / 'run', 'fixture')


def test_each_worker_owns_its_provider(tmp_path, monkeypatch):
    cfg, p, tasks = setup(tmp_path)
    barrier = threading.Barrier(4, timeout=8)
    owners = []
    class FakeProvider:
        def __init__(self, *args):
            self.owner = threading.get_ident()
        def generate(self, task, p):
            assert self.owner == threading.get_ident()
            owners.append(self.owner)
            barrier.wait()
            return valid(task, p)
    monkeypatch.setattr('src.factorial_study.generation.BoundedProvider', FakeProvider)
    report = run_generation(tasks, {'p1': p}, cfg, tmp_path / 'run', 'fixture')
    assert report['complete'] and len(set(owners)) == 4


def test_resume_keeps_attempt_count_for_queued_retry(tmp_path):
    cfg, p, tasks = setup(tmp_path)
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    task = tasks[0]
    # A first attempt completed with a transient error, but dispatch stopped
    # before its retry. Resume must start at 2, not get two fresh attempts.
    (run_dir / 'generation_state.json').write_text(json.dumps({
        'fingerprint': 'fixture', 'attempts_reserved': 1, 'tokens_reserved_upper_bound': 1,
        'actual_total_tokens_reported': 0, 'completed': {}, 'failed': {}, 'in_flight': {},
        'attempts_by_task': {task['task_id']: 1}}))
    calls = 0
    class Invalid:
        def generate(self, task, p):
            nonlocal calls
            calls += 1
            return '{}', {'usage': {}, 'api_called': False}
    report = run_generation([task], {'p1': p}, cfg, run_dir, 'fixture', Invalid())
    assert calls == 1 and report['reserved_requests'] == 2
    record = json.loads((run_dir / 'factorial_raw_outputs.jsonl').read_text())
    assert record['attempt'] == 2 and not record['contract_valid']
