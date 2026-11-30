"""Run matched baseline and frozen schedule on three new Twitter15 source posts."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
import subprocess
import sys

from run_api import ROOT, write

EVENTS = ('524586367456919552', '521821037726797824', '507242819623587841')
EXTRA = {'baseline': [], 'phased': ['--early-activation', '0.20', '--early-minutes', '9',
                                   '--prompt-policy', 'active', '--active-prompt-minutes', '30']}


def launch(folder, event, arm):
    log_path = folder / f'{event}-{arm}.log'
    argv = [sys.executable, '-u', str(ROOT / 'run_api.py'), '--transfer-event', event,
            '--temperature', '0.4', '--concurrency', '4', *EXTRA[arm]]
    print(f'Starting {event} {arm}', flush=True)
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    with log_path.open('w', encoding='utf-8') as log:
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
    with log_path.open(encoding='utf-8') as log:
        first = log.readline().rstrip('\r\n')
    result = dict(event=event, arm=arm, exit_code=result.returncode,
                  run=first[5:] if first.startswith('run: ') else None, command=argv)
    write(log_path.with_suffix('.json'), result)
    print(f"Finished {event} {arm}: exit {result['exit_code']}", flush=True)
    return result


if __name__ == '__main__':
    folder = ROOT / 'runs' / datetime.now().strftime('transfer-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    print(f'Suite: {folder}', flush=True)
    jobs = [(event, arm) for event in EVENTS for arm in EXTRA]
    write(folder / 'plan.json', {'events': EVENTS, 'arms': EXTRA, 'seed': 42, 'minutes': 90,
                                 'temperature': 0.4, 'concurrency_per_arm': 4})
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(launch, folder, event, arm) for event, arm in jobs]
        results = [future.result() for future in futures]
    write(folder / 'runs.json', results)
    sys.exit(any(row['exit_code'] for row in results))
