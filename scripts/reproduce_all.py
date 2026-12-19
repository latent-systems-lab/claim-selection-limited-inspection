"""Resume offline analyses from archived responses, without API calls."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
STEPS = ('normalize', 'historical', 'historical_checks', 'new_analysis', 'publication',
         'dependence', 'extra_checks', 'integrity', 'posthoc', 'main_tables', 'exploratory')
INVENTORY_EXCLUDED_DIRS = {
    '__pycache__', '.pytest_cache', '.git', '.venv', 'venv', '.aws', '.ssh',
    '.secrets', 'secrets', 'credentials',
}
INVENTORY_EXCLUDED_SUFFIXES = {'.pem', '.key', '.p12', '.pfx', '.secret'}


def inventory_file_allowed(path):
    """Keep machine-local credentials out of fingerprints and workflow reports."""
    relative = path.relative_to(ROOT)
    parts = relative.parts
    name = path.name.lower()
    if any(part.lower() in INVENTORY_EXCLUDED_DIRS for part in parts[:-1]):
        return False
    if name.startswith('.env') and name != '.env.example':
        return False
    if path.suffix.lower() in INVENTORY_EXCLUDED_SUFFIXES:
        return False
    if name.startswith(('credentials', 'service-account', 'id_')):
        return False
    if name in {'known_hosts'}:
        return False
    return True


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inventory():
    # Parallel directory reads speed up inventory of the many small files.
    paths = []
    for folder, dirs, names in os.walk(ROOT, followlinks=False):
        dirs[:] = [d for d in dirs if d not in INVENTORY_EXCLUDED_DIRS
                   and Path(folder, d) != ROOT / 'results/reproduced']
        paths.extend(p for n in names if inventory_file_allowed(p := Path(folder, n)))
    with ThreadPoolExecutor(max_workers=16) as pool:
        return dict(zip((p.relative_to(ROOT).as_posix() for p in paths), pool.map(digest, paths)))


def stage_outputs(step, out):
    base = out / 'study_run/outputs'
    specs = {
        'normalize': [base / 'live/normalized'],
        'historical': [base / 'historical_production/artifact_policy_replays.parquet', base / 'historical_production/joint_reliability.parquet'],
        'historical_checks': [base / 'historical_production/VALIDATION.md', base / 'historical_production/historical_condition_contrasts.csv'],
        'new_analysis': [base / 'live/analysis'],
        'publication': [base / 'live/publication'],
        'dependence': [base / 'methodology_validation/validation.json', base / 'methodology_validation/dependency_bootstrap_sensitivity.csv', base / 'methodology_validation/dependency_clusters.csv'],
        'extra_checks': [base / 'methodology_validation/extra_validation.json'],
        'integrity': [base / 'methodology_validation/final_integrity_checks.json'],
        'posthoc': [out / 'posthoc'],
        'main_tables': [out / 'main_tables'],
        'exploratory': [out / 'exploratory'],
    }
    paths = []
    for path in specs[step]:
        paths.extend(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else paths.append(path)
    # Replay cache entries are fingerprinted internally; verify final products here.
    paths = [p for p in paths if 'replay_cache' not in p.parts and 'cache' not in p.parts]
    return {p.relative_to(out).as_posix(): digest(p) for p in paths}


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', nargs='+', choices=STEPS, default=list(STEPS))
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()
    if os.name == 'nt':
        parser.error('Use Linux/WSL: historical modules require POSIX resource accounting and symlinks.')
    out = ROOT / 'results/reproduced'
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (out / '.workflow.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another reproduction process owns this output directory.')
    state_path = out / 'workflow.json'
    print('Verifying archived inputs and code...', flush=True)
    before = inventory()
    # Release reports and prose documentation do not change computed estimates.
    # Code, environments, configuration, analysis source and research inputs do.
    scientific_inputs = {k:v for k,v in before.items() if k.split('/')[0] not in ('audit',)
                         and not k.endswith('.md') and k != 'CITATION.cff'}
    fingerprint = hashlib.sha256(json.dumps(scientific_inputs, sort_keys=True).encode()).hexdigest()
    prior = json.loads(state_path.read_text()) if state_path.exists() else {}
    if prior and prior.get('input_fingerprint') != fingerprint:
        if not args.no_resume:
            parser.error('Inputs/code changed; inspect changes, then use --no-resume. Archived results are untouched.')
        prior = {}
    state = prior or {'input_fingerprint': fingerprint, 'steps': {}, 'api_calls': 0,
                      'production_replays': 10000, 'bootstrap_replicates': 10000}
    run_dir = out / 'study_run'
    run_dir.mkdir(exist_ok=True)
    for name, source in (('datasets', ROOT / 'results/reference'),
                         ('manifests', ROOT / 'configs/manifests'),
                         ('prompts', ROOT / 'prompts')):
        target = run_dir / name
        if not target.exists():
            target.symlink_to(source, target_is_directory=True)
    live = run_dir / 'outputs/live'
    live.mkdir(parents=True, exist_ok=True)
    if not (live / 'responses').exists():
        (live / 'responses').symlink_to(ROOT / 'data/responses/factorial', target_is_directory=True)
    packages = ('numpy', 'pandas', 'scipy', 'matplotlib', 'pyarrow', 'pydantic', 'PyYAML', 'pytest')
    versions = {name: importlib.metadata.version(name) for name in packages}
    atomic_json(out / 'environment.json', {'python': sys.version, 'platform': sys.platform, 'packages': versions})
    started = time.monotonic()
    failure = None
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for step in (s for s in STEPS if s in args.steps):
        old = state['steps'].get(step, {})
        hashes = old.get('outputs', {})
        if (not args.no_resume and old.get('status') == 'passed' and hashes
                and all((out / p).is_file() and digest(out / p) == h for p, h in hashes.items())):
            print('RESUME:', step, flush=True)
            continue
        index = STEPS.index(step)
        dependencies = STEPS[:index] if step not in ('historical',) else ()
        if any(state['steps'].get(s, {}).get('status') != 'passed' for s in dependencies):
            parser.error('Run missing predecessor stages before ' + step)
        # A recomputed predecessor invalidates any completed dependent stages.
        for later in STEPS[index + 1:]:
            state['steps'].pop(later, None)
        log_path = out / (step + '.log')
        print('RUN:', step, flush=True)
        tick = time.monotonic()
        state['steps'][step] = {'status': 'running'}
        atomic_json(state_path, state)
        with log_path.open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/reproduction_step.py'), step, str(run_dir)],
                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        products = stage_outputs(step, out) if result.returncode == 0 else {}
        state['steps'][step] = {'status': 'passed' if result.returncode == 0 else 'failed',
                                'exit_code': result.returncode, 'seconds': time.monotonic() - tick,
                                'outputs': {log_path.name: digest(log_path), **products}}
        atomic_json(state_path, state)
        print(state['steps'][step]['status'].upper() + ':', step, flush=True)
        if result.returncode:
            print(log_path.read_text(encoding='utf-8')[-5000:], flush=True)
            failure = step
            break
    after = inventory()
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    state.update(source_files_unchanged=not changed, changed_source_files=changed,
                 last_execution_seconds=time.monotonic() - started,
                 implemented_stages_complete=all(state['steps'].get(s, {}).get('status') == 'passed' for s in STEPS))
    atomic_json(state_path, state)
    if changed:
        raise RuntimeError('Protected source files changed: ' + repr(changed))
    if failure:
        return 1
    print('Requested stages completed without API calls. See results/reproduced/workflow.json.')
    print('Stage success means the implemented stages completed; it does not verify every reported value.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
