"""Run the frozen 20-event prompt comparison with a selected initial topology."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
from time import monotonic

HERE = Path(__file__).resolve().parent
SIMULATOR = HERE.parent / 'run_api.py'
sys.path.insert(0, str(HERE.parent))
from run_api import TOPICS_FILE, USERS_FILE, extend_cohort, read_initial_network, twitter15_reference


MANIFEST = HERE / 'plan-manifest.json'
PHASES = (0, 3, 10, 30)
MINUTES = list(range(0, 91, 3))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def prepare_topology(args, plan):
    count = plan['cohort_agents']
    if args.topology == 'digg2009':
        path = args.inputs/'digg-network-600.json'
        expected_edges = plan['digg_directed_edges']
    else:
        with USERS_FILE.open(newline='', encoding='utf-8') as handle:
            users = list(csv.DictReader(handle))
        follows = [set(ast.literal_eval(row['following_agentid_list'])) for row in users]
        original = tuple(frozenset(group) for group in follows)
        if len(original) != 111 or sum(map(len, original)) != 85:
            raise ValueError('Unexpected original OASIS community')
        extend_cohort(users, follows, count)
        if tuple(follows[:111]) != original:
            raise ValueError('The expanded cohort changed an original edge')
        path = args.output/'oasis-expanded-network-600.json'
        expected_edges = 447
        edges = [[i, j] for i, group in enumerate(follows) for j in sorted(group)]
        network = dict(agent_count=count, edges=edges)
        if path.exists():
            if read(path) != network:
                raise ValueError('The saved expanded OASIS graph differs from the regenerated graph')
        else:
            save(path, network)
    graph, fingerprint = read_initial_network(path, count)
    if sum(map(len, graph)) != expected_edges:
        raise ValueError('Wrong initial graph edge count')
    if sum(plan['root_agent'] in group for group in graph) != 73:
        raise ValueError('Wrong publisher indegree')
    args.network = path
    args.network_spec = dict(name=args.topology, sha256=fingerprint, edges=expected_edges,
                             root_indegree=73, agent_count=count)


def verify_inputs(folder, plan):
    for name, expected in plan['source_hashes'].items():
        if digest(folder / name) != expected:
            raise ValueError(f'Frozen input did not match its SHA-256: {name}')
    with (folder / 'Twitter15.txt').open(newline='', encoding='utf-8') as f:
        texts = {event: text for _, event, text, _ in csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)}
    with TOPICS_FILE.open(newline='', encoding='utf-8') as f:
        oasis_texts = {r['id']: r['source_tweet'] for r in csv.DictReader(f) if r['source'] == 'twitter15'}
    with (folder / 'Twitter15_label_All.txt').open(newline='', encoding='utf-8-sig') as f:
        groups = {r[2]: r[1] for r in csv.reader(f, delimiter='\t')}
    prepared = {r['event']: r for r in read(folder / 'events.json')}
    recorded = {r['event']: r for r in read(folder / 'curves.json') if r['status'] == 'complete'}
    cases = plan['cases']
    case_ids = {r['event'] for r in cases}
    case_groups = {groups[e] for e in case_ids}
    case_similar = {prepared[e]['story_group'] for e in case_ids}
    if not (len(cases) == len(case_ids) == len(case_groups) == len(case_similar) == 20):
        raise ValueError('Expected 20 distinct events, source groups and similar-headline groups')
    if Counter(c['mode'] for c in cases) != dict.fromkeys(('4A', '4B', '4C', '4D'), 5):
        raise ValueError('Incorrect propagation-class quotas')
    calibration = set(plan['calibration_events'])
    if (len(calibration) != 988 or calibration & case_ids
            or case_groups & {groups[e] for e in calibration}
            or case_similar & {prepared[e]['story_group'] for e in calibration}):
        raise ValueError('Calibration set must have 988 disjoint source and headline groups')
    archive = folder / 'dataset.zip'
    for case in cases:
        event = case['event']
        if (case['original_group'] != groups[event]
                or case['similar_headline_group'] != prepared[event]['story_group']
                or case['mode'] != prepared[event]['mode']
                or not texts[event] == oasis_texts.get(event, texts[event]) == case['source_text']):
            raise ValueError(f'Mismatched event metadata: {event}')
        raw, tree = twitter15_reference(archive, event, 90)
        if (sha256(tree).hexdigest() != case['reference_tree_sha256']
                or raw['scale'][::3] != case['reference_curve_3m']):
            raise ValueError(f'Mismatched reference curve: {event}')
    curves = {e: recorded[e]['actual'] for e in calibration}
    if any(len(y) != 31 or y[0] != 1 or not 45 <= y[-1] <= 299
           or any(a > b for a, b in zip(y, y[1:])) for y in curves.values()):
        raise ValueError('Calibration curve outside the planned bounds')
    return curves


def hazard_for(curves, capacity, caps):
    rates = []
    for a, b, cap in zip(PHASES, PHASES[1:], caps):
        new = sum(y[b] - y[a] for y in curves)
        opportunities = sum(capacity - y[t] for y in curves for t in range(a, b))
        rates.append(min(cap, new / opportunities))
    return rates


def expectation(rates, capacity):
    remaining = capacity - 1.
    result = [1.]
    for a, b, rate in zip(PHASES, PHASES[1:], rates):
        for _ in range(a, b):
            remaining *= 1 - rate
            result.append(capacity - remaining)
    return result


def score(sim, actual):
    if len(sim) != 31 or len(actual) != 31:
        raise ValueError('Scoring requires all 31 checkpoints')
    errors = [s - y for s, y in zip(sim, actual)]
    growth_sim, growth_real = sim[-1] - sim[0], actual[-1] - actual[0]
    shape = mean(abs((s - sim[0]) / growth_sim - (y - actual[0]) / growth_real)
                 for s, y in zip(sim, actual))*100 if growth_sim and growth_real else None
    metrics = dict(mae=mean(map(abs, errors)), end_mae=abs(errors[-1]), end_bias=errors[-1],
                   shape_mae_pp=shape, end_count=sim[-1])
    for a, b in zip(PHASES, PHASES[1:]):
        start, end = 3*a, 3*b
        metrics[f'growth_{start}_{end}'] = sim[b] - sim[a]
        metrics[f'growth_error_{start}_{end}'] = abs(sim[b] - sim[a] - (actual[b] - actual[a]))
    return metrics


def probability_model(plan, calibration):
    caps = [plan['activation'] * p for p in plan['conditional_exposure']]
    capacity = plan['cohort_agents']
    pooled = hazard_for(list(calibration.values()), capacity, caps)
    prediction = expectation(pooled, capacity)
    out = {}
    for case in plan['cases']:
        observed = case['reference_curve_3m']
        fitted = hazard_for([observed], capacity, caps)
        fitted_curve = expectation(fitted, capacity)
        out[case['case']] = {
            'A': dict(curve=prediction, score=score(prediction, observed)),
            'A_retrospective': dict(curve=fitted_curve, score=score(fitted_curve, observed), rates=fitted),
        }
    return dict(calibration_events=len(calibration), pooled_repost_probabilities=pooled,
                pooled_repost_if_exposed=[q/cap for q, cap in zip(pooled, caps)], cases=out)


def expected_exposure(plan, seed):
    activation = random.Random(seed)
    exposure = random.Random(f'exposure:{seed}')
    result = []
    for rounds, exposure_rate in zip((range(1, 4), range(4, 11), range(11, 31)), plan['conditional_exposure']):
        for step in rounds:
            for agent in range(plan['cohort_agents']):
                if activation.random() < plan['activation'] and exposure.random() < exposure_rate:
                    result.append((step, agent))
    return result


def simulation_config(plan, args, case, seed, arm):
    return dict(source_id=case['event'], seed=seed, rounds=30, minutes_per_round=3,
                users=plan['cohort_agents'], following_edges=args.network_spec['edges'],
                initial_follow_network='file', model=plan['model'], temperature=plan['temperature'],
                activation_probability=plan['activation'], prompt_policy='baseline',
                early_activation=None, exposure_probabilities=plan['conditional_exposure'],
                local_ports=args.ports, phase_policy=read(args.inputs/'policy.json') if arm == 'C' else None)


def validated_run(folder, plan, args, case, seed, arm):
    summary = read(folder/'summary.json')
    config = read(folder/'config.json')
    expected = simulation_config(plan, args, case, seed, arm)
    wrong = [k for k, v in expected.items() if config.get(k) != v]
    bank = plan['source_hashes']['bank.json'] if arm == 'C' else None
    hashes = config['input_sha256']
    if (wrong or summary['status'] != 'complete' or config.get('personal_prompt_sha256') != bank
            or hashes.get('initial_follow_network.json') != args.network_spec['sha256']
            or hashes.get('twitter15/source-texts.tsv') != plan['source_hashes']['Twitter15.txt']
            or hashes.get(f"twitter15/tree/{case['event']}.txt") != case['reference_tree_sha256']):
        raise ValueError(f'Run configuration or full-run status mismatch: {folder}, keys={wrong}')
    with (folder/'curves.csv').open(encoding='utf-8', newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if int(r['minute']) % 3 == 0]
    simulation = [int(r['sim_scale']) for r in rows]
    actual = [int(r['real_scale']) for r in rows]
    expected_exposed = expected_exposure(plan, seed)
    actions = [json.loads(line) for line in (folder/'actions.jsonl').read_text(encoding='utf-8').splitlines()]
    sequence = [(r['round'], r['agent']) for r in actions]
    if ([int(r['minute']) for r in rows] != MINUTES or actual != case['reference_curve_3m']
            or simulation[0] != 1 or simulation[-1] > plan['cohort_agents']
            or any(a > b for a, b in zip(simulation, simulation[1:]))
            or sequence != expected_exposed or summary['api_decisions'] != len(sequence)
            or sum(r['action'] == 'repost' for r in actions) != simulation[-1] - 1):
        raise ValueError(f'Checkpoint or exposure sequence validation failed: {folder}')
    return dict(curve=simulation, score=score(simulation, actual), decisions=len(sequence),
                exposure_sha256=sha256(json.dumps(sequence).encode()).hexdigest(),
                actions=summary['actions'], path=folder.relative_to(args.output).as_posix())


def run_arm(args, plan, case, seed, arm):
    root = args.output/'llm'/case['case']/str(seed)/arm
    root.mkdir(parents=True, exist_ok=True)
    prior = sorted(root.glob('attempt-*'))
    for attempt in reversed(prior):
        if attempt.is_dir() and (attempt/'summary.json').exists():
            try:
                return validated_run(attempt, plan, args, case, seed, arm)
            except (ValueError, KeyError, OSError):
                continue
    number = max((int(x.name.split('-')[1].split('.')[0]) for x in prior), default=0)
    for offset in (1, 2):
        folder = root/f'attempt-{number+offset:03d}'
        log = folder.with_suffix('.log')
        command = [
            sys.executable, '-u', str(SIMULATOR),
            '--transfer-event', case['event'], '--twitter15-archive', str(args.inputs/'dataset.zip'),
            '--twitter15-source-texts', str(args.inputs/'Twitter15.txt'),
            '--initial-follow-network', str(args.network),
            '--cohort-size', str(plan['cohort_agents']), '--steps', str(plan['rounds']),
            '--local-vllm-ports', *map(str, args.ports), '--model', plan['model'],
            '--temperature', str(plan['temperature']), '--activation', str(plan['activation']),
            '--exposure-probabilities', *map(str, plan['conditional_exposure']),
            '--concurrency', str(args.requests_per_run), '--max-requests', '1600',
            '--compact-requests', '--seed', str(seed), '--output-dir', str(folder),
        ]
        if arm == 'C':
            command.extend(['--personal-prompt-bank', str(args.inputs/'bank.json'),
                            '--policy-file', str(args.inputs/'policy.json')])
        with log.open('w', encoding='utf-8') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            return validated_run(folder, plan, args, case, seed, arm)
    raise RuntimeError(f'{case["case"]}/{seed}/{arm} failed twice; see {log}')


def run_pair(args, plan, case, seed):
    directory = args.output/'llm'/case['case']/str(seed)
    order = ('B', 'C') if (seed + int(case['case'][-1])) % 2 else ('C', 'B')
    arms = {arm: run_arm(args, plan, case, seed, arm) for arm in order}
    if arms['B']['exposure_sha256'] != arms['C']['exposure_sha256']:
        raise ValueError(f'Exposure pairing failed for {case["case"]}/{seed}')
    receipt = dict(case=case['case'], event=case['event'], mode=case['mode'], seed=seed,
                   arms=arms, exposure_verified=True)
    save(directory/'pair.json', receipt)
    return receipt


def summarize_scores(values):
    return {key: (mean(present) if (present := [v[key] for v in values if v[key] is not None]) else None)
            for key in values[0]}


def interval(differences):
    rng = random.Random(42)
    boot = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(6000))
    return [boot[149], boot[5849]]


def report(output, plan, probability, pairs):
    cases = []
    run_rows = []
    for case in plan['cases']:
        code = case['case']
        evidence = [p for p in pairs if p['case'] == code]
        if {p['seed'] for p in evidence} != set(plan['seed_pairs']):
            raise ValueError(f'Missing paired seed: {code}')
        actual = case['reference_curve_3m']
        arms = probability['cases'][code].copy()
        for arm in ('B', 'C'):
            runs = [p['arms'][arm] for p in evidence]
            arms[arm] = dict(
                curve=[mean(vals) for vals in zip(*(r['curve'] for r in runs))],
                score=summarize_scores([r['score'] for r in runs]),
                shape_count=sum(r['score']['shape_mae_pp'] is not None for r in runs),
            )
        identity = {k:case[k] for k in ('case','event','mode','topic','source_text')}
        cases.append(dict(**identity, actual=actual, arms=arms))
        for arm in ('A', 'A_retrospective'):
            run_rows.append(dict(**identity, arm=arm, seed=None, decisions=0, **arms[arm]['score']))
        for p in evidence:
            for arm, run in p['arms'].items():
                run_rows.append(dict(**identity, arm=arm, seed=p['seed'], decisions=run['decisions'], **run['score']))

    def summarize(items):
        means = {arm: summarize_scores([c['arms'][arm]['score'] for c in items])
                 for arm in ('A','B','C','A_retrospective')}
        d = [c['arms']['C']['score']['mae'] - c['arms']['B']['score']['mae'] for c in items]
        return dict(events=len(items), arms=means, paired_mae_c_minus_b=mean(d),
                    paired_mae_95_interval=interval(d),
                    improved=sum(v < -1e-9 for v in d), ties=sum(abs(v) <= 1e-9 for v in d))

    summary = dict(status='complete', evaluated_pairs=len(pairs), llm_runs=len(pairs)*2,
                   verified_exposure_pairs=sum(p['exposure_verified'] for p in pairs),
                   total_llm_decisions=sum(sum(r['decisions'] for r in p['arms'].values()) for p in pairs),
                   pooled_repost_probabilities=probability['pooled_repost_probabilities'],
                   overall=summarize(cases), by_mode={mode:summarize([c for c in cases if c['mode']==mode])
                                                      for mode in ('4A','4B','4C','4D')})
    save(output/'case-curves.json', cases)
    save(output/'pairs.json', sorted(pairs, key=lambda p: (p['case'], p['seed'])))
    for filename, records in (
            ('per-run.csv', run_rows),
            ('per-event.csv', [dict(case=c['case'], event=c['event'], mode=c['mode'], topic=c['topic'],
                                    arm=arm, **r['score']) for c in cases for arm,r in c['arms'].items()])):
        with (output/filename).open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    save(output/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ports', nargs='+', type=int, default=[18551, 18552, 18553, 18554])
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--requests-per-run', type=int, default=24)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--topology', choices=('digg2009', 'oasis-expanded'), default='digg2009')
    parser.add_argument('--probability-only', action='store_true')
    args = parser.parse_args()
    args.inputs, args.output = args.inputs.resolve(), args.output.resolve()
    plan = read(MANIFEST)
    args.output.mkdir(parents=True, exist_ok=True)
    print('Verifying frozen inputs and event groups.', flush=True)
    calibration = verify_inputs(args.inputs, plan)
    prepare_topology(args, plan)
    print(f'Initial topology: {args.network_spec}', flush=True)
    probability = probability_model(plan, calibration)
    save(args.output/'probability.json', probability)
    print(f'Probability model fit on {len(calibration)} external cases: {probability["pooled_repost_probabilities"]}', flush=True)
    if args.probability_only:
        return 0
    version = subprocess.check_output(['git','rev-parse','HEAD'], cwd=HERE, text=True).strip()
    spec = dict(git_commit=version, plan_sha256=digest(MANIFEST), ports=args.ports,
                requests_per_run=args.requests_per_run,
                oasis_topics_sha256=digest(TOPICS_FILE), oasis_users_sha256=digest(USERS_FILE),
                topology=args.network_spec)
    if args.model_path:
        spec['model'] = {name:digest(args.model_path/name) for name in
                         ('config.json','tokenizer.json','model.safetensors.index.json')}
    locked = args.output/'run-spec.json'
    if locked.exists():
        if read(locked) != spec:
            raise ValueError('Cannot resume with a different Git revision, model, or inputs')
    else:
        save(locked, spec)
    jobs = [(case, seed) for case in plan['cases'] for seed in plan['seed_pairs']]
    first, *rest = jobs
    start = monotonic()
    print(f'Pilot {first[0]["case"]} seed {first[1]} (90 minutes each arm).', flush=True)
    pairs = [run_pair(args, plan, *first)]
    failures = []
    print('Pilot passed; both arms used the planned, identical agent exposure sequence.', flush=True)

    def progress():
        finished = len(pairs) + len(failures)
        eta = (monotonic() - start)*(len(jobs)-finished)/finished
        save(args.output/'progress.json', dict(total_pairs=len(jobs), complete_pairs=len(pairs),
             failed=failures, elapsed_seconds=monotonic()-start, estimated_remaining_seconds=eta))
        return eta

    progress()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {pool.submit(run_pair,args,plan,case,seed): (case['case'],seed) for case,seed in rest}
        for future in as_completed(active):
            code,seed = active[future]
            try:
                pair = future.result()
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                failures.append(dict(case=code,seed=seed,reason=str(error)))
                progress()
                print(f'{code} seed {seed} failed: {error}', flush=True)
                continue
            pairs.append(pair)
            eta = progress()
            b,c = [pair['arms'][k]['score']['mae'] for k in ('B','C')]
            print(f'{len(pairs)}/{len(jobs)} pairs complete | {code} seed {seed} | '
                  f'B MAE {b:.2f}, C MAE {c:.2f} | ETA {eta/60:.1f} min', flush=True)
    if failures:
        print(f'{len(failures)} failed pairs. Relaunch the same Git revision to retry them.', flush=True)
        return 1
    result = report(args.output, plan, probability, pairs)
    print(json.dumps(result['overall'], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
