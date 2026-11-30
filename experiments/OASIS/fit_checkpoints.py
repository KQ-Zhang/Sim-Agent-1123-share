"""Fit a shared exposure schedule to three Twitter15 count checkpoints with local Qwen."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
from urllib.request import urlopen
import time

from local_vllm import write

EVENTS = ('536962520477470720', '532106726539939841')
CHECKPOINTS = (9, 30, 90)
GRID = ((.40, .58, .75), (.16, .30, .45), (.09, .16, .25))


def wait_ready(ports):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            for port in ports:
                with urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=2) as response:
                    assert 'qwen35-4b' in {row['id'] for row in json.load(response)['data']}
            return
        except (OSError, AssertionError):
            time.sleep(3)
    raise RuntimeError('Both Qwen replicas did not become ready')


def run_one(args, label, event, probabilities, minutes, seed):
    out = args.output / f'{label}-{event}'
    out.mkdir()
    source = out / 'sim'
    command = [sys.executable, '-u', str(Path(__file__).with_name('run_api.py')), '--transfer-event', event,
               '--local-vllm-ports', *map(str, args.ports), '--model', 'qwen35-4b', '--temperature', '0.4',
               '--steps', str(minutes // 3), '--cohort-size', '600', '--max-requests', '2500',
               '--concurrency', '16', '--early-activation', '0.20', '--early-minutes', '9',
               '--prompt-policy', 'active', '--active-prompt-minutes', '30', '--policy-file', str(args.policy),
               '--seed', str(seed), '--exposure-probabilities', *map(str, probabilities),
               '--output-dir', str(source)]
    if getattr(args, 'personal_prompt_bank', None) is not None:
        command.extend(['--personal-prompt-bank', str(args.personal_prompt_bank)])
    with (out / 'simulation.log').open('w', encoding='utf-8') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    for name in ('config.json', 'summary.json', 'curves.csv', 'diagnostics.json'):
        shutil.copyfile(source / name, out / name)
    cfg = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'complete' and cfg['seed'] == seed and cfg['source_id'] == event
    with (out / 'curves.csv').open(encoding='utf-8', newline='') as handle:
        values = {int(row['minute']): [int(row['sim_scale']), int(row['real_scale'])] for row in csv.DictReader(handle)
                  if int(row['minute']) % 3 == 0}
    assert list(values) == list(range(0, minutes + 1, 3))
    return dict(event=event, run=source.name, folder=out.name, decisions=summary['api_decisions'],
                checkpoints={t: values[t] for t in CHECKPOINTS if t <= minutes},
                curve_mae=mean(abs(s-r) for s, r in values.values()))


def pair(args, label, probabilities, minutes, seed=42):
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(run_one, args, label, event, probabilities, minutes, seed) for event in EVENTS]
        outcomes = [task.result() for task in tasks]
    errors = [row['checkpoints'][minutes][0]-row['checkpoints'][minutes][1] for row in outcomes]
    receipt = dict(label=label, probabilities=probabilities, minutes=minutes, seed=seed, events=outcomes,
                   target_bias=mean(errors), target_mse=mean(e*e for e in errors))
    print(f'{label}: p={probabilities}; minute {minutes} pairs {[r["checkpoints"][minutes] for r in outcomes]}', flush=True)
    return receipt


def fit(args):
    args.output.mkdir()
    wait_ready(args.ports)
    selected = []
    trials = []
    for index, (minute, grid) in enumerate(zip(CHECKPOINTS, GRID)):
        stage = []
        def test(p):
            schedule = [*selected, p, *([1.] * (2-index))]
            receipt = pair(args, f'fit-{minute}-{p:.3f}', schedule, minute)
            stage.append(receipt)
            trials.append(receipt)
            write(args.output / 'trials.json', trials)
        for p in grid:
            test(p)
        # A single refinement near the zero of the average signed error.
        low, high = sorted(stage, key=lambda row: abs(row['target_bias']))[:2]
        if low['target_bias'] != high['target_bias']:
            p, q = low['probabilities'][index], high['probabilities'][index]
            interp = round(p - low['target_bias'] * (q-p) / (high['target_bias']-low['target_bias']), 3)
            if .01 <= interp <= .95 and all(abs(interp-x) >= .01 for x in grid):
                test(interp)
        best = min(stage, key=lambda row: row['target_mse'])
        selected.append(best['probabilities'][index])
        print(f'Locked through {minute}: {selected}', flush=True)
    fitted = min((row for row in trials if row['minutes'] == 90), key=lambda row: row['target_mse'])
    control = pair(args, 'control', [1., 1., 1.], 90)
    check = pair(args, 'seed-check', selected, 90, seed=43)
    write(args.output / 'fit-result.json', dict(checkpoints=CHECKPOINTS, probabilities=selected,
                                               fitted=fitted, control=control, seed_check=check,
                                               training_events=EVENTS, method='sequential pooled checkpoint MSE'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--policy', type=Path, default=Path('candidate-1.json'))
    p.add_argument('--ports', type=int, nargs=2, default=[18531,18532])
    fit(p.parse_args())
