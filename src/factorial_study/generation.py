"""Bounded, resumable generation. Only called after explicit runner execution flag."""
from __future__ import annotations

import copy
import json
import random
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from src.llm.providers import DummyProvider, OpenAICompatibleProvider
from .common import append_json, digest, dump_json, read_jsonl, validate_factorial_contract


class BudgetExceeded(RuntimeError):
    pass


class BoundedProvider:
    """Use existing client's schema, but enforce an output token cap on every call."""
    def __init__(self, model: str, settings: dict):
        self.model = model
        self.settings = settings
        self.dummy = DummyProvider() if model == 'dummy' else None
        self.adapter = None

    def generate(self, task: dict, pool):
        if self.dummy is not None:
            # Dummy fixtures are mechanics checks; they do not simulate treatment effects.
            text = self.dummy.generate(task['prompt'], pool, 'goal_directed', task['target_n'], task['seed'])
            return text, {'api_called': False, 'provider': 'dummy', 'usage': {}, 'response_model': 'dummy'}
        if self.adapter is None:
            self.adapter = OpenAICompatibleProvider(self.model, retries=1, exact_size_primary=True,
                                                     reasoning_effort=self.settings.get('reasoning_effort'))
        request = {'model': self.model,
                   'messages': [{'role': 'system', 'content': 'You are an artifact composition agent.'},
                                {'role': 'user', 'content': task['prompt']}],
                   'response_format': self.adapter._response_format(pool, task['target_n'], True),
                   'max_completion_tokens': int(self.settings['max_completion_tokens']),
                   'seed': task['seed']}
        if self.settings.get('reasoning_effort'):
            request['reasoning_effort'] = self.settings['reasoning_effort']
        else:
            request['temperature'] = float(self.settings.get('temperature', 0.2))
        response = self.adapter.client.with_options(timeout=float(self.settings.get('request_timeout_seconds', 120))).chat.completions.create(**request)
        message = response.choices[0].message
        # Do not serialize SDK objects, credentials, URLs, or exception bodies to manifests.
        metadata = {'api_called': True, 'provider': 'openai_compatible', 'response_model': response.model,
                    'response_id': response.id, 'usage': response.usage.model_dump() if response.usage else {},
                    'finish_reason': response.choices[0].finish_reason, 'refused': bool(getattr(message, 'refusal', None))}
        return message.content or '', metadata


def input_token_bound(prompt: str) -> int:
    # Conservative bound rather than a tokenizer-specific price estimate. Includes schema/system allowance.
    return len(prompt.encode('utf-8')) + 4096


class RequestPacer:
    """Shared smooth RPM/TPM pacing, including attempts, not one limiter per worker."""
    def __init__(self, settings: dict):
        self.rpm = float(settings.get('requests_per_minute') or 0)
        self.tpm = float(settings.get('tokens_per_minute') or 0)
        if self.rpm < 0 or self.tpm < 0:
            raise ValueError('Rate limits cannot be negative')
        self.next_start = 0.0
        self.cooldown_until = 0.0

    def delay(self, now: float) -> float:
        return max(0.0, self.next_start - now, self.cooldown_until - now)

    def consume(self, now: float, reserved_tokens: int) -> None:
        interval = max(60 / self.rpm if self.rpm else 0,
                       60 * reserved_tokens / self.tpm if self.tpm else 0)
        self.next_start = now + interval


def retry_policy(exc: Exception, attempt: int, settings: dict) -> tuple[bool, bool, float]:
    """Return retryable, stop-new-requests, delay; never serialize exception bodies."""
    status = getattr(exc, 'status_code', None)
    code = getattr(exc, 'code', None)
    body = getattr(exc, 'body', None)
    if isinstance(body, dict):
        error = body.get('error', body)
        if isinstance(error, dict):
            code = code or error.get('code')
    fatal_codes = {'insufficient_quota', 'credit_balance_exhausted',
                   'organization_spend_limit_exceeded', 'project_spend_limit_exceeded',
                   'organization_usage_limit_exceeded', 'invalid_api_key', 'model_not_found'}
    if code in fatal_codes or status in {400, 401, 403, 404, 422}:
        return False, True, 0.0
    transient = status in {408, 409, 429, 500, 502, 503, 504} or isinstance(exc, (TimeoutError, ConnectionError))
    transient = transient or type(exc).__name__ in {'APITimeoutError', 'APIConnectionError'}
    if not transient:
        return False, True, 0.0
    delay = float(settings.get('retry_backoff_seconds', 1.0)) * 2 ** (attempt - 1)
    response = getattr(exc, 'response', None)
    headers = getattr(response, 'headers', {}) or {}
    header = headers.get('retry-after') or headers.get('Retry-After')
    if header is not None:
        try:
            suggested = float(header)
        except (ValueError, TypeError):
            try:
                date = parsedate_to_datetime(str(header))
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                suggested = (date - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                suggested = 0.0
        delay = max(delay, suggested)
    # A long server delay is never shortened to the configured retry allowance.
    if delay > float(settings.get('max_retry_delay_seconds', 120)):
        return False, True, delay
    return True, False, delay + random.uniform(0.0, 0.25)


def run_generation(tasks: list[dict], pools: dict, config: dict, run_dir: Path,
                   fingerprint: str, provider=None) -> dict:
    """Exclusive local lock prevents accidental concurrent spending into one ledger."""
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / 'generation.lock'
    try:
        lock = lock_path.open('x', encoding='utf-8')
    except FileExistsError as exc:
        raise RuntimeError('Generation directory is locked. Inspect the active/interrupted process before recovery.') from exc
    try:
        import os
        lock.write(json.dumps({'process_id': os.getpid(), 'fingerprint': fingerprint}))
        lock.close()
        return _run_generation_locked(tasks, pools, config, run_dir, fingerprint, provider)
    finally:
        lock.close()
        lock_path.unlink(missing_ok=True)


def _run_generation_locked(tasks: list[dict], pools: dict, config: dict, run_dir: Path,
                           fingerprint: str, provider=None) -> dict:
    settings = config['generation']
    model = settings['model_name']
    concurrency = settings.get('concurrency', 1)
    if type(concurrency) is not int or not 1 <= concurrency <= 64:
        raise ValueError('concurrency must be an integer between 1 and 64')
    state_path = run_dir / 'generation_state.json'
    attempts_path = run_dir / 'generation_attempts.jsonl'
    canonical_path = run_dir / 'factorial_raw_outputs.jsonl'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['fingerprint'] != fingerprint:
            raise ValueError('Resume fingerprint mismatch: config, model, source, prompts or implementation changed')
        if state.get('in_flight'):
            raise RuntimeError('Interrupted requests have uncertain status. Inspect state/attempt logs before recovery; no automatic repeat.')
    else:
        state = {'fingerprint': fingerprint, 'attempts_reserved': 0, 'tokens_reserved_upper_bound': 0,
                 'actual_total_tokens_reported': 0, 'completed': {}, 'failed': {}, 'in_flight': {}}
    state['in_flight'] = {}
    state['stopped_reason'] = None
    task_map = {t['task_id']: t for t in tasks}
    if len(task_map) != len(tasks):
        raise ValueError('Duplicate scheduled task IDs')
    existing = read_jsonl(canonical_path) if canonical_path.exists() else []
    if len({x['task_id'] for x in existing}) != len(existing):
        raise ValueError('Duplicate canonical generation task IDs')
    for record in existing:
        task = task_map.get(record['task_id'])
        if task is None or task['prompt_hash'] != record['prompt_hash']:
            raise ValueError('Existing raw output does not match the scheduled prompt')
        if digest(record['raw_output']) != record['raw_output_hash']:
            raise ValueError('Raw output hash mismatch')
        state['completed'][record['task_id']] = record['raw_output_hash']
    canonical_ids = {x['task_id'] for x in existing}
    if set(state['completed']) - canonical_ids:
        raise ValueError('Completed task lacks canonical raw output')
    if set(state['completed']) & set(state['failed']):
        raise ValueError('Task is marked both completed and failed')
    if (set(state['completed']) | set(state['failed'])) - set(task_map):
        raise ValueError('Ledger contains tasks outside the schedule')
    # Count reservations across resumes, including a retry that had not yet
    # been submitted when another task stopped dispatch. Never reset to attempt 1.
    attempts_by_task = state.setdefault('attempts_by_task', {})
    if attempts_path.exists():
        for record in read_jsonl(attempts_path):
            key = record['task_id']
            attempts_by_task[key] = max(attempts_by_task.get(key, 0), int(record['attempt']))
    max_attempts = int(settings['max_attempts_per_task'])
    for task in tasks:
        key = task['task_id']
        if key not in state['completed'] and attempts_by_task.get(key, 0) >= max_attempts:
            state['failed'].setdefault(key, {'error_type': 'AttemptsExhausted', 'attempts': attempts_by_task[key]})
    dump_json(state_path, state)
    pending = deque((task, attempts_by_task.get(task['task_id'], 0) + 1, 0.0) for task in tasks
                    if task['task_id'] not in state['completed'] and task['task_id'] not in state['failed'])
    local = threading.local()
    def generate_one(task):
        # One client per thread; mutable provider metadata is never shared.
        if provider is not None:
            return provider.generate(task, pools[task['pool_id']])
        if not hasattr(local, 'provider'):
            local.provider = BoundedProvider(model, settings)
        return local.provider.generate(task, pools[task['pool_id']])
    pacer = RequestPacer(settings)
    in_flight = {}
    stopped = False
    budget_error = None
    def halt(reason):
        nonlocal stopped
        stopped = True
        state['stopped_reason'] = reason
    executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix='llm')
    try:
        while (pending and not stopped) or in_flight:
            now = time.monotonic()
            # Main thread alone reserves budget, dispatches work, and writes files.
            while pending and not stopped and len(in_flight) < concurrency and pacer.delay(now) <= 0:
                ready = next((i for i, (_, _, due) in enumerate(pending) if due <= now), None)
                if ready is None:
                    break
                task, attempt, due = pending[ready]
                del pending[ready]
                bound = input_token_bound(task['prompt'])
                reservation = bound + int(settings['max_completion_tokens'])
                if bound > int(settings['max_input_tokens_upper_bound']):
                    budget_error = BudgetExceeded('Input size bound exceeds cap')
                elif state['attempts_reserved'] + 1 > int(settings['max_requests']):
                    budget_error = BudgetExceeded('Global request cap reached')
                elif state['tokens_reserved_upper_bound'] + reservation > int(settings['max_total_tokens_upper_bound']):
                    budget_error = BudgetExceeded('Global conservative token cap reached')
                if budget_error:
                    halt('budget_exhausted')
                    break
                state['attempts_reserved'] += 1
                state['tokens_reserved_upper_bound'] += reservation
                attempts_by_task[task['task_id']] = attempt
                state['in_flight'][task['task_id']] = {'attempt': attempt, 'started_utc': datetime.now(timezone.utc).isoformat()}
                dump_json(state_path, state)
                pacer.consume(now, reservation)
                record = {**copy.deepcopy(task), 'artifact_id': 'fx-' + task['task_id'], 'model_name': model,
                          'prompt_condition': task['condition'], 'prompt_text': task['prompt'],
                          'timestamp': datetime.now(timezone.utc).isoformat(), 'attempt': attempt}
                record.pop('prompt')
                future = executor.submit(generate_one, task)
                in_flight[future] = (task, attempt, record)
                now = time.monotonic()
            if not in_flight:
                if pending and not stopped:
                    delay = max(pacer.delay(time.monotonic()), min(x[2] for x in pending) - time.monotonic(), 0.001)
                    time.sleep(delay)
                continue
            timeout = None
            if pending and not stopped and len(in_flight) < concurrency:
                timeout = max(pacer.delay(time.monotonic()), min(x[2] for x in pending) - time.monotonic(), 0.001)
            done, _ = wait(in_flight, timeout=timeout, return_when=FIRST_COMPLETED)
            for future in done:
                task, attempt, record = in_flight.pop(future)
                task_id = task['task_id']
                try:
                    text, metadata = future.result()
                except Exception as exc:
                    retryable, fatal, delay = retry_policy(exc, attempt, settings)
                    append_json(attempts_path, {**record, 'error_type': type(exc).__name__,
                                               'contract_valid': False, 'retryable': retryable,
                                               'retry_delay_seconds': delay})
                    if fatal:
                        halt('provider_error_requires_attention')
                    if getattr(exc, 'status_code', None) in {429, 503}:
                        pacer.cooldown_until = max(pacer.cooldown_until, time.monotonic() + delay)
                    if retryable and attempt < max_attempts and not stopped:
                        pending.appendleft((task, attempt + 1, time.monotonic() + delay))
                    else:
                        state['failed'][task_id] = {'error_type': type(exc).__name__, 'attempts': attempt}
                else:
                    state['actual_total_tokens_reported'] += int(metadata.get('usage', {}).get('total_tokens', 0))
                    valid, validation = validate_factorial_contract(text, pools[task['pool_id']], task['target_n'])
                    record.update(raw_output=text, raw_output_hash=digest(text), generation_metadata=metadata,
                                  contract_valid=valid, validation=validation,
                                  received_utc=datetime.now(timezone.utc).isoformat())
                    append_json(attempts_path, record)
                    if valid or attempt == max_attempts or stopped:
                        append_json(canonical_path, record)
                        state['completed'][task_id] = record['raw_output_hash']
                    else:
                        pending.appendleft((task, attempt + 1, time.monotonic()))
                del state['in_flight'][task_id]
                dump_json(state_path, state)
        # Already-reserved requests are collected even after a budget/fatal stop.
        # The ledger retains all reservations and never silently reruns failed tasks.
    finally:
        executor.shutdown(wait=True)
    if budget_error:
        raise budget_error
    final_records = read_jsonl(canonical_path) if canonical_path.exists() else []
    invalid_count = sum(record.get('contract_valid') is not True for record in final_records)
    collection_complete = len(state['completed']) == len(tasks) and not state['failed']
    return {'scheduled_tasks': len(tasks), 'canonical_outputs': len(state['completed']),
            'valid_canonical_outputs': len(final_records) - invalid_count,
            'invalid_canonical_outputs': invalid_count,
            'failed_tasks': len(state['failed']), 'reserved_requests': state['attempts_reserved'],
            'tokens_reserved_upper_bound': state['tokens_reserved_upper_bound'],
            'actual_total_tokens_reported': state['actual_total_tokens_reported'],
            'concurrency': concurrency, 'requests_per_minute': pacer.rpm, 'tokens_per_minute': pacer.tpm,
            'stopped_reason': state['stopped_reason'],
            'collection_complete': collection_complete,
            'complete': collection_complete and invalid_count == 0}
