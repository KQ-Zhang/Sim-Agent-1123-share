"""Fit three effective exposure rates for each valid Twitter15 cascade."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from statistics import mean
from time import monotonic
from uuid import uuid4
from zipfile import ZipFile

from run_api import twitter15_reference


ENDS = (9, 30, 90)
ACTIVATION = (.30, .20, .20)
PRIOR_EFFECTIVE = (.20 * .662, .10 * .16, .10 * .09)
SELECTION_SEED = 48
CHECK_SEEDS = (49, 50)
PORTS = (18541, 18542, 18543, 18544)
SIMULATOR = Path(__file__).with_name('run_api.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def input_events(archive, texts):
    with ZipFile(archive) as bundle:
        tree_ids = [Path(name).stem for name in bundle.namelist()
                    if '/twitter15/tree/' in name and name.endswith('.txt')]
    with texts.open(encoding='utf-8', newline='') as handle:
        text_rows = list(csv.reader(handle, delimiter='\t', quoting=csv.QUOTE_NONE))
    text_ids = [event for _, event, text, _ in text_rows if text.strip()]
    if len(tree_ids) != len(set(tree_ids)) or len(text_rows) != len(set(text_ids)):
        raise ValueError('Duplicate or empty Twitter15 input')
    if set(tree_ids) != set(text_ids) or not all(event.isdigit() for event in tree_ids):
        raise ValueError('Twitter15 trees and source texts must match one to one')
    events = []
    for event in sorted(tree_ids):
        try:
            ref, _ = twitter15_reference(archive, event, 90)
        except ValueError as error:
            events.append(dict(event=event, input_error=str(error)))
        else:
            events.append(dict(event=event, reference=ref['scale'][::3]))
    return events


def run_trial(args, event, exposure, end, seed):
    event_dir = args.output / 'trials' / event
    event_dir.mkdir(parents=True, exist_ok=True)
    key = f'{end}-s{seed}-' + '-'.join(f'{p:.6f}' for p in exposure)
    receipt = event_dir / f'{key}.json'
    if receipt.exists():
        return json.loads(receipt.read_text(encoding='utf-8'))
    for attempt in range(2):
        run = event_dir / f'{key}-{uuid4().hex[:8]}'
        log_path = run.with_suffix('.log')
        command = [
            sys.executable, '-u', str(SIMULATOR), '--transfer-event', event,
            '--twitter15-archive', str(args.archive), '--twitter15-source-texts', str(args.texts),
            '--output-dir', str(run), '--compact-requests',
            '--local-vllm-ports', *map(str, PORTS), '--model', 'qwen35-4b',
            '--temperature', '0.4', '--steps', str(end // 3), '--cohort-size', '600',
            '--max-requests', '18000', '--concurrency', '24', '--early-minutes', '9',
            '--early-activation', str(ACTIVATION[0]), '--activation', str(ACTIVATION[1]),
            '--policy-file', str(args.policy), '--personal-prompt-bank', str(args.bank),
            '--seed', str(seed), '--exposure-probabilities', *map(str, exposure),
        ]
        with log_path.open('w', encoding='utf-8') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            break
    else:
        raise RuntimeError(f'Simulation failed after retries: {log_path}')
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    if (summary['status'], config['source_id'], config['seed'], config['exposure_probabilities']) != (
            'complete', event, seed, list(exposure)):
        raise ValueError(f'Unexpected trial configuration: {run}')
    with (run / 'curves.csv').open(encoding='utf-8', newline='') as handle:
        rows = [row for row in csv.DictReader(handle) if int(row['minute']) % 3 == 0]
    if [int(row['minute']) for row in rows] != list(range(0, end + 1, 3)):
        raise ValueError(f'Incomplete trajectory: {run}')
    simulated = [int(row['sim_scale']) for row in rows]
    actual = [int(row['real_scale']) for row in rows]
    result = dict(seed=seed, end=end, exposure=exposure, run=run.name,
                  simulated=simulated, actual=actual,
                  mae=mean(abs(s - y) for s, y in zip(simulated, actual)),
                  decisions=summary['api_decisions'])
    save_json(receipt, result)
    return result


def fit_event(args, event, reference):
    exposure = []
    simulated_end = 1
    trials = []
    for index, end in enumerate(ENDS):
        begin = (0, *ENDS)[index]
        needed = max(0, reference[end // 3] - simulated_end)
        # A scale-informed starting point, followed by actual model rollouts.
        guess = needed / ((end - begin) / 3 * max(100, 600 - simulated_end)
                          * ACTIVATION[index] * .55)
        prior = PRIOR_EFFECTIVE[index] / ACTIVATION[index]
        stage = {}

        def evaluate(probability):
            probability = round(max(0., min(1., probability)), 6)
            if probability not in stage:
                schedule = [*exposure, probability, *([0.] * (2 - index))]
                trial = run_trial(args, event, schedule, end, SELECTION_SEED)
                if trial['actual'] != reference[:end // 3 + 1]:
                    raise ValueError(f'Mismatched reference for {event}')
                stage[probability] = trial
                trials.append(trial)
            return stage[probability]

        def rank(trial):
            return trial['mae'], sum(trial['exposure'])

        evaluate(guess)
        if min(stage.values(), key=rank)['mae'] > 0:
            evaluate(guess * .55)
            evaluate(max(guess * 1.55, .006))
            evaluate(prior)
            best = min(stage.values(), key=rank)
            p = best['exposure'][index]
            tested = sorted(stage)
            if len(tested) > 1:
                neighbor = min((q for q in tested if q != p), key=lambda q: abs(q - p))
                evaluate((p + neighbor) / 2)
        winner = min(stage.values(), key=rank)
        exposure.append(winner['exposure'][index])
        simulated_end = winner['simulated'][-1]
    prior = [round(rate / active, 6) for rate, active in zip(PRIOR_EFFECTIVE, ACTIVATION)]
    baseline = run_trial(args, event, prior, 90, SELECTION_SEED)
    best = min((winner, baseline), key=rank)
    exposure = best['exposure']
    validate = [run_trial(args, event, exposure, 90, seed) for seed in CHECK_SEEDS]
    return dict(event=event, status='complete', reference=reference, activation=ACTIVATION,
                exposure=exposure, effective=[round(a * p, 8) for a, p in zip(ACTIVATION, exposure)],
                selection=best, check=validate, baseline=baseline, search=trials,
                check_mae=mean(row['mae'] for row in validate))


def summarize(output, events, results):
    columns = ['event', 'status', 'reason', 'actual_90', 'search_mae',
               'fresh_seed_mae', 'prior_effective_mae']
    for start, end in zip((0, *ENDS), ENDS):
        columns.extend(f'{name}_{start}_{end}' for name in ('activation', 'exposure', 'effective'))
    temp = output / 'best-configs.tmp'
    with temp.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        for item in events:
            event = item['event']
            result = results.get(event)
            row = dict(event=event, status='pending')
            if 'input_error' in item:
                row.update(status='invalid_reference', reason=item['input_error'])
            else:
                row['actual_90'] = item['reference'][-1]
            if result:
                row.update(status=result['status'])
                if result['status'] == 'complete':
                    row.update(search_mae=result['selection']['mae'],
                               fresh_seed_mae=result['check_mae'],
                               prior_effective_mae=result['baseline']['mae'])
                    for i, (start, end) in enumerate(zip((0, *ENDS), ENDS)):
                        for name in ('activation', 'exposure', 'effective'):
                            row[f'{name}_{start}_{end}'] = result[name][i]
                else:
                    row['reason'] = result['reason']
            writer.writerow(row)
    temp.replace(output / 'best-configs.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--archive', type=Path, default=Path('dataset.zip'))
    parser.add_argument('--texts', type=Path, default=Path('Twitter15.txt'))
    parser.add_argument('--bank', type=Path, default=Path('refit-bank.json'))
    parser.add_argument('--policy', type=Path, default=Path('refit-policy.json'))
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    for key in ('output', 'archive', 'texts', 'bank', 'policy'):
        setattr(args, key, getattr(args, key).absolute())
    args.output.mkdir(parents=True, exist_ok=True)
    print('Checking Twitter15 text/tree pairs and reference curves...', flush=True)
    manifest_path = args.output / 'manifest.json'
    inputs = (
        args.archive, args.texts, args.bank, args.policy, SIMULATOR,
        SIMULATOR.with_name('local_vllm.py'), Path(__file__),
        SIMULATOR.parent / 'upstream/data/twitter_dataset/all_topics.csv',
        SIMULATOR.parent / 'upstream/data/twitter_dataset/anonymous_topic_200_1h/False_Business_0.csv',
    )
    manifest = dict(sha256={path.name: digest(path) for path in inputs},
                    activation=list(ACTIVATION), selection_seed=SELECTION_SEED,
                    check_seeds=list(CHECK_SEEDS), phase_end_minutes=list(ENDS),
                    objective='mean absolute cumulative unique participant error on 0:3:90')
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest != {k: cached[k] for k in manifest}:
            raise ValueError('Existing results have different inputs or search settings')
        events = cached['events']
    else:
        events = input_events(args.archive, args.texts)
        save_json(manifest_path, dict(**manifest, events=events))
    paths = args.output / 'events'
    paths.mkdir(exist_ok=True)
    results = {}
    for file in paths.glob('*.json'):
        result = json.loads(file.read_text(encoding='utf-8'))
        if result['status'] == 'complete':
            results[result['event']] = result
    valid = [e for e in events if 'reference' in e]
    pending = [e for e in valid if e['event'] not in results]
    summarize(args.output, events, results)
    print(f'{len(events)} total | {len(valid)} fit-ready | {len(events)-len(valid)} invalid | '
          f'{len(results)} already complete | {args.workers} workers', flush=True)
    start = monotonic()
    submitted = 0
    finished = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(fit_event, args, e['event'], e['reference']): e['event'] for e in pending}
        submitted = len(jobs)
        for task in as_completed(jobs):
            event = jobs[task]
            try:
                result = task.result()
            except Exception as error:
                result = dict(event=event, status='failed', reason=str(error))
            results[event] = result
            save_json(paths / f'{event}.json', result)
            summarize(args.output, events, results)
            finished += 1
            elapsed = monotonic() - start
            eta_hours = elapsed / finished * (submitted - finished) / 3600
            status = (f"MAE {result['selection']['mae']:.2f}, fresh {result['check_mae']:.2f}, "
                      f"effective {result['effective']}") if result['status'] == 'complete' else result['reason']
            completed = sum(r['status'] == 'complete' for r in results.values())
            print(f'{completed}/{len(valid)} complete | {finished}/{submitted} processed this launch '
                  f'| current-rate ETA {eta_hours:.1f}h | {event}: {status}', flush=True)
            if finished >= 12 and completed == 0:
                for job in jobs:
                    job.cancel()
                raise RuntimeError('First 12 events failed. Check service and logs before restarting.')
    failed = [r['event'] for r in results.values() if r['status'] != 'complete']
    print(f'Finished: {len(valid)-len(failed)} complete, {len(failed)} failed, '
          f'{len(events)-len(valid)} invalid references | {args.output / "best-configs.csv"}', flush=True)
    return bool(failed)


if __name__ == '__main__':
    raise SystemExit(main())