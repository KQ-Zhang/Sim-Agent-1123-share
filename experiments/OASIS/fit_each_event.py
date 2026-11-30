"""Use the same Qwen simulator to estimate per-event checkpoint fit as a calibration diagnostic."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from fit_checkpoints import CHECKPOINTS, EVENTS, run_one, wait_ready, write

START = (((.45, .58), (.15, .26), (.04, .10)),
         ((.85, 1.), (.48, .72), (.08, .19)))


def next_probability(data):
    under = sorted((row for row in data if row[1] < 0), key=lambda r: abs(r[1]))
    over = sorted((row for row in data if row[1] > 0), key=lambda r: abs(r[1]))
    rank = sorted(data, key=lambda r: abs(r[1]))
    a, b = (under[0], over[0]) if under and over else rank[:2]
    p = a[0] - a[1] * (b[0] - a[0]) / (b[1] - a[1]) if a[1] != b[1] else a[0] + (.06 if a[1] < 0 else -.06)
    p = round(min(1., max(0., p)), 3)
    used = {r[0] for r in data}
    if p in used:
        p = next((round(y, 3) for offset in (.01, -.01, .025, -.025, .05, -.05)
                  if 0. <= (y := p + offset) <= 1. and round(y, 3) not in used), p)
    return p


def event_fit(args, idx):
    event = EVENTS[idx]
    selected, stages, trials = [], [], []
    for stage, (minute, first) in enumerate(zip(CHECKPOINTS, START[idx])):
        evidence = []
        for attempt in range(5):
            if attempt < 2:
                p = first[attempt]
            else:
                p = next_probability(evidence)
            if attempt >= 2 and any(row['p'] == p and max(row['checkpoints']) == minute for row in trials):
                break
            probabilities = [*selected, p, *([1.] * (2-stage))]
            outcome = run_one(args, f'event-fit-{minute}-{p:.3f}', event, probabilities, minute, 42)
            count, ref = outcome['checkpoints'][minute]
            previous_count = stages[-1]['checkpoints'][CHECKPOINTS[stage-1]][0] if stage else 1
            if not evidence and p:
                evidence.append((0., previous_count - ref))
            evidence.append((p, count-ref))
            trials.append(dict(p=p, error=count-ref, **outcome))
            write(args.output / f'trials-{event}.json', trials)
            print(f'{event} at {minute}: p={p}; {count} vs {ref}', flush=True)
            if abs(count-ref) <= 2:
                break
        best = min((row for row in trials if minute in row['checkpoints']
                    and max(row['checkpoints']) == minute), key=lambda row: abs(row['error']))
        selected.append(best['p'])
        stages.append(best)
    return dict(event=event, probabilities=selected, final=stages[-1],
                stage_winners=stages, target_mae=mean(abs(s-r) for s,r in stages[-1]['checkpoints'].values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--policy', type=Path, default=Path('candidate-1.json'))
    p.add_argument('--ports', type=int, nargs=2, default=[18531,18532])
    args = p.parse_args()
    args.output.mkdir()
    wait_ready(args.ports)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda index: event_fit(args, index), range(len(EVENTS))))
    write(args.output / 'event-fit-result.json', rows)
