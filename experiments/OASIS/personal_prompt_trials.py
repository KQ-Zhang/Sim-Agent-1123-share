"""Run paired personal-prompt trials with frozen shared exposure probabilities."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fit_checkpoints import EVENTS, run_one, wait_ready, write

HOLDOUT = ('518870005677826050', '532275383430041600')
EXPOSURE = [0.662, 0.16, 0.09]

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--case-set',choices=['train','holdout'],required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[42])
    p.add_argument('--policy',type=Path,default=Path('candidate-1.json'))
    p.add_argument('--personal-prompt-bank',type=Path)
    p.add_argument('--ports',type=int,nargs=2,default=[18531,18532])
    args = p.parse_args()
    args.output.mkdir()
    wait_ready(args.ports)
    rows = []
    for seed in args.seeds:
        events = EVENTS if args.case_set=='train' else HOLDOUT
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(run_one,args,f'seed-{seed}',event,EXPOSURE,90,seed) for event in events]
            for job in jobs:
                row = job.result()
                row['seed'] = seed
                rows.append(row)
                print(row, flush=True)
        write(args.output / 'runs.json', rows)
