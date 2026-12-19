"""Isolated offline adapter around existing scientific functions."""
from pathlib import Path
import argparse
import json
import runpy
import shutil
import socket
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'study'))
sys.path.insert(0, str(ROOT))


def deny_network(*args, **kwargs):
    raise RuntimeError('Network is disabled during cached-output reproduction')


def prefill_one(task):
    from scientific_analysis import cached_audit_matrix
    artifact, cache = task
    cached_audit_matrix(artifact, cache, replays=10000, seed=20261203)


def prefill(live):
    import numpy as np
    import pandas as pd
    from study_common import load_pools, SOURCE
    frame = pd.read_parquet(live / 'normalized/artifacts.parquet')
    scales = {p.pool_id:float(np.std([c.value for c in p.claims])) for p in load_pools(SOURCE)}
    cache = live / 'analysis/replay_cache'
    tasks = []
    for row in frame[frame.valid_output.eq(True)].to_dict('records'):
        artifact = dict(request_id=row['request_id'],pool_id=row['pool_id'],
                        selected_ids=list(row['selected_ids']),selected_values=[float(x) for x in row['selected_values']],
                        selected_unsupported=[bool(x) for x in row['selected_unsupported']],pool_value_std=scales[row['pool_id']])
        tasks.append((artifact,cache))
    with ProcessPoolExecutor(max_workers=4) as executor:
        for i,_ in enumerate(executor.map(prefill_one,tasks,chunksize=4)):
            if (i+1)%500 == 0: print('Replay cache ready:',i+1,'/',len(tasks),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step')
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    socket.socket.connect = deny_network
    socket.socket.connect_ex = deny_network
    socket.create_connection = deny_network
    run_dir = args.run_dir.resolve()
    out = run_dir.parent
    live = run_dir / 'outputs/live'
    step = args.step
    if step == 'normalize':
        from normalize import normalize_batch
        _, report = normalize_batch(live / 'responses', live / 'normalized', 'live')
        print(json.dumps(report, indent=2))
        if not report['complete']:
            raise RuntimeError('Cached response batch is incomplete; final analyses are blocked')
    elif step in ('historical', 'historical_checks'):
        import historical_production as history
        history.OUT = run_dir / 'outputs/historical_production'
        if step == 'historical':
            sys.argv = [sys.argv[0], '--workers', '4']
            history.main()
        else:
            import historical_validate_report
            import historical_extra_results
            historical_validate_report.main()
            historical_extra_results.main()
    elif step == 'new_analysis':
        from analyze import analyze
        prefill(live)
        print(json.dumps(analyze(live / 'normalized/artifacts.parquet', live / 'analysis', replays=10000, bootstrap=10000), indent=2))
    elif step == 'publication':
        from publication_exports import export
        print(json.dumps(export(live / 'normalized/artifacts.parquet', live / 'analysis/audit_replays.parquet',
                                live / 'analysis/statistical_results.csv', live / 'analysis/ranking_diagnostics.csv',
                                live / 'publication'), indent=2))
    elif step in ('dependence', 'extra_checks', 'integrity'):
        import methodology_validation as method
        method.ROOT = run_dir
        method.OUT = run_dir / 'outputs/methodology_validation'
        if step == 'dependence':
            method.main()
        elif step == 'extra_checks':
            import methodology_validation_extra
            methodology_validation_extra.main()
        else:
            runpy.run_path(str(ROOT / 'study/methodology_validation_finalize.py'), run_name='__main__')
    elif step == 'posthoc':
        sys.path.insert(0, str(ROOT / 'scripts/posthoc'))
        import posthoc_selection_robustness as posthoc
        posthoc.main(argparse.Namespace(data_root=run_dir, output=out / 'posthoc'))
    elif step == 'main_tables':
        import validate_main_tables
        sys.argv = [sys.argv[0], '--root', str(ROOT), '--output', str(out / 'main_tables')]
        validate_main_tables.main()
        import validate_semantic_review
        validate_semantic_review.validate(ROOT, out / 'main_tables')
    elif step == 'exploratory':
        import os
        work = out / 'exploratory'
        if work.exists():
            shutil.rmtree(work)
        (work / 'inputs').mkdir(parents=True)
        for src in [live / 'analysis/statistical_results.csv', live / 'analysis/ranking_diagnostics.csv',
                    live / 'publication/table_joint_audit_outcomes.csv', live / 'publication/table_factorial_cell_results.csv',
                    live / 'publication/table_pool_feasibility.csv',
                    run_dir / 'outputs/methodology_validation/wording_quality_flags.csv',
                    run_dir / 'outputs/methodology_validation/dependency_clusters.csv']:
            shutil.copy2(src, work / 'inputs' / src.name)
        os.environ['EXPLORATORY_ROOT'] = str(work)
        runpy.run_path(str(ROOT / 'scripts/exploratory_contrasts.py'), run_name='__main__')
    else:
        parser.error('Unknown stage: ' + step)


if __name__ == '__main__':
    main()
