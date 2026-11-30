"""Single entry point for the archived OASIS E0–E3 experiment implementations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


OASIS = Path(__file__).resolve().parents[1]
REPO = OASIS.parents[1]
RUNS = OASIS / 'runs'
DATA = REPO / 'tmp/twitter-prefix-audit-20261123'
ARCHIVE = DATA / 'dataset.zip'
TEXTS = DATA / 'Twitter15.txt'
DIGG_INPUTS = RUNS / 'digg2009-prompt-comparison-plan-20261129/inputs'
CONFIG = Path(__file__).resolve().parent / 'config'


def frozen_input(archive, bundled):
    path = CONFIG / bundled
    return path if path.is_file() else RUNS / archive


BASELINE_GRAPH = frozen_input(
    'oasis-expanded-topology-comparison-20261129/results/oasis-expanded-network-600.json',
    'oasis-expanded-network-600.json',
)
EXPOSURE_POLICY = frozen_input('prompt-search-20261128-2RRNDCMF/candidate-1.json',
                               'exposure-policy.json')


# Each command delegates to the original implementation. Its CLI stays available.
COMMANDS = {
    'e0-fit': ('fit_twitter15_probability.py', (), 'Fit retrospective probabilities from an E0 manifest'),
    'e0-predict': ('digg_comparison/run.py', (DIGG_INPUTS, '--probability-only'),
                   'Replay the frozen 20-event probability comparison'),
    'e0-report': ('extract_paper_baselines.py', (RUNS,), 'Align archived probability and LLM curves'),
    'e1-fit': ('compare_twitter15_graph_fits.py', ('--archive', ARCHIVE, '--texts', TEXTS,
                                                 '--oasis', BASELINE_GRAPH),
               'Fit the four archived topology variants on the same eligible Twitter15 events'),
    'e1-equivalent': ('fit_twitter15_equivalent.py', ('--archive', ARCHIVE, '--texts', TEXTS),
                      'Run the earlier chronological topology and branching comparison'),
    'e1-compare-digg': ('digg_comparison/compare_topologies.py', (),
                        'Compare existing paired Digg and expanded OASIS LLM runs'),
    'e1-replay-digg': ('digg_comparison/run.py', (DIGG_INPUTS,),
                       'Rerun either topology in the frozen 20-event LLM experiment'),
    'e2-fit': ('fit_checkpoints.py', ('--policy', EXPOSURE_POLICY),
               'Calibrate a shared exposure schedule on two archived training events'),
    'e2-per-event': ('fit_each_event.py', ('--policy', EXPOSURE_POLICY),
                     'Replay the event-specific exposure calibration'),
    'e2-replay': ('run_api.py', ('--cohort-size', 600, '--steps', 30, '--max-requests', 18000,
                                '--model', 'qwen35-4b', '--local-vllm-ports', 18531, 18532,
                                '--twitter15-archive', ARCHIVE, '--twitter15-source-texts', TEXTS,
                                '--trace-exposures'), 'Run a single activity/exposure configuration'),
    'e3-gepa': ('gepa_twitter15.py', (), 'Build the manifest, run baseline, search and test GEPA'),
    'e3-extend': ('gepa_twitter15_extend.py', (), 'Replay the historical GEPA continuation'),
}


def prepare_manifest(argv):
    parser = argparse.ArgumentParser(prog='run.py e0-prepare', description='Build the E0 input manifest.')
    parser.add_argument('output', type=Path)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--texts', type=Path, default=TEXTS)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(OASIS))
    from fit_twitter15_exposure import input_events

    result = {'activation': [.30, .20, .20], 'events': input_events(args.archive, args.texts)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False)
        file.write('\n')
    print(f'{len(result["events"])} events -> {args.output}')
    return 0


def main():
    descriptions = {'e0-prepare': 'Build a 31-checkpoint input manifest from dataset.zip and source texts',
                    **{name: details[2] for name, details in COMMANDS.items()}}
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='\n'.join(f'{name:17} {description}' for name, description in descriptions.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('command', nargs='?', choices=descriptions)
    parser.add_argument('arguments', nargs=argparse.REMAINDER, metavar='ARGS')
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == 'e0-prepare':
        return prepare_manifest(args.arguments)
    script, defaults, _ = COMMANDS[args.command]
    return subprocess.call([sys.executable, str(OASIS / script),
                            *map(str, defaults), *args.arguments])


if __name__ == '__main__':
    raise SystemExit(main())
