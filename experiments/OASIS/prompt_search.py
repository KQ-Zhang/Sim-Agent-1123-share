"""Build aggregate feedback, propose bounded prompt variants, and rank Twitter15 search runs."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
from statistics import mean
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from run_api import ACTIVE_GUIDANCE, check_policy, write

EVENTS = ('536962520477470720', '532106726539939841')
PHASES = ((0, 9), (9, 30), (30, 60), (60, 90))


def measure(run):
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    if summary['status'] != 'complete':
        raise ValueError(f'Incomplete run {run.name}')
    with (run / 'curves.csv').open(encoding='utf-8', newline='') as f:
        values = {int(r['minute']): (int(r['sim_scale']), int(r['real_scale']))
                  for r in csv.DictReader(f) if int(r['minute']) % 3 == 0}
    trace = json.loads((run / 'diagnostics.json').read_text(encoding='utf-8'))
    assert list(values) == list(range(0, 91, 3)) and len(trace) == 30
    assert sum(row['active'] for row in trace) == summary['api_decisions']
    assert all(sum(row['decision_ports'].values()) == row['active'] for row in trace)
    return dict(run=run.name, config=config, requested=summary['api_decisions'],
                checkpoints=[dict(minute=t, simulated=values[t][0], reference=values[t][1])
                             for t in (0, 3, 6, 9, 15, 30, 45, 60, 90)],
                mae=mean(abs(s-r) for s, r in values.values()),
                early_mae=mean(abs(values[t][0]-values[t][1]) for t in (3, 6, 9)),
                final_error=values[90][0]-values[90][1],
                phases=[dict(window=[lo, hi], simulated_growth=values[hi][0]-values[lo][0],
                             reference_growth=values[hi][1]-values[lo][1],
                             eligible_exposures=sum(r['eligible_exposed'] for r in trace if lo < r['minute'] <= hi),
                             first_exposures=sum(r['eligible_first_exposure'] for r in trace if lo < r['minute'] <= hi),
                             likes=sum(r['actions'].get('like_post',0) for r in trace if lo < r['minute'] <= hi))
                        for lo, hi in PHASES])


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def propose(folder, baselines, env_file, model):
    from dotenv import load_dotenv
    load_dotenv(env_file, override=False)
    base = os.environ['LCD_API_BASE'].rstrip('/')
    key = os.environ['LCD_API_KEY']
    parts = urlsplit(base)
    if parts.scheme != 'https' or not parts.netloc or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError('Optimizer requires the existing HTTPS API endpoint')
    endpoint = base if base.endswith('/chat/completions') else base + '/chat/completions'
    evidence = [{k:v for k,v in run.items() if k not in ('run','config')} for run in baselines]
    task = (
        'Design exactly three distinct, reusable English social action prompt variants. '
        'We calibrate a fixed 600-agent Twitter-like community against observed cumulative unique users. '
        'The metric is mean absolute user-count error at three-minute points. Match strong early bursts '
        'without overshooting, preserve plausible residual growth. An agent sees its own profile, current '
        'feed (author, is_repost, likes, text), prior_feed_exposures (number of earlier rounds it saw '
        'the event), minute and allowed action letters. The same rule is applied independently to every agent. '
        'Only early guidance (through minute 30) and late guidance (after minute 30) can change. '
        'Model always chooses one menu letter; platform, temperature and activation are fixed. '
        'Propose different variants along a spectrum of selectivity, including one that gates on audience '
        'relevance and distinguishes repeated exposure from independent evidence. Give positive criteria '
        'for when to repost and when to like or do nothing. Never encode event names, target counts, '
        'fixed shares or knowledge of ground truth. Likes in evidence include previously sharing agents; '
        'eligible exposures are counts of active users who had not shared when shown the feed. '
        'Use up to 350 characters per stage and one short sentence per rationale. Return only JSON: {"candidates":[{"early":"...","late":"...","rationale":"..."}]}.'
    )
    payload = dict(model=model, temperature=0.4, max_tokens=12288, messages=[
        dict(role='system', content=task),
        dict(role='user',content=json.dumps(dict(manual_early=ACTIVE_GUIDANCE,manual_late='',
                                               training_evidence=evidence)))])
    req = Request(endpoint, json.dumps(payload).encode(),
                  {'Content-Type':'application/json', 'Authorization':'Bearer '+key})
    write(folder / 'optimizer-input.json', payload)
    for attempt in range(3):
        try:
            with build_opener(NoRedirect()).open(req, timeout=100) as response:
                raw = json.load(response)
            break
        except (URLError, TimeoutError) as error:
            status = error.code if isinstance(error, HTTPError) else None
            if attempt == 2 or status is not None and status not in (429, 500, 502, 503, 504):
                raise RuntimeError(f'Optimizer request failed: {type(error).__name__}, HTTP {status}') from None
            time.sleep(2 ** attempt)
    if not isinstance(raw.get('choices'), list) or not raw['choices']:
        error = raw.get('error') or {}
        raise RuntimeError('Optimizer returned no choices; provider code: ' + str(error.get('code', 'unknown')))
    choice = raw['choices'][0]
    if choice.get('finish_reason') != 'stop':
        write(folder / 'optimizer-incomplete.json', dict(finish_reason=choice.get('finish_reason'),
                                                         usage=raw.get('usage')))
        raise RuntimeError(f"Optimizer response ended with {choice.get('finish_reason')!r}")
    text = (choice['message'].get('content') or '').strip()
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text)
    candidates = json.loads(text)['candidates']
    if not isinstance(candidates,list) or len(candidates) != 3:
        raise ValueError('Expected exactly three optimizer candidates')
    policies = [check_policy({k: row[k] for k in ('early','late')}) for row in candidates]
    if len({tuple(row.values()) for row in policies}) != 3:
        raise ValueError('Optimizer produced duplicate candidates')
    write(folder / 'optimizer-output.json', dict(model=raw.get('model'), usage=raw.get('usage'), candidates=candidates))
    for i, policy in enumerate(policies, 1):
        write(folder / f'candidate-{i}.json', policy)


def analyze(folder):
    paths = sorted(p for p in folder.glob('run-*') if (p / 'summary.json').is_file())
    arms = {}
    for path in paths:
        arm = path.name.split('-', 2)[2]
        row = measure(path)
        arms.setdefault(arm, {})[row['config']['source_id']] = row
    base = arms['manual']
    if set(base) != set(EVENTS):
        raise ValueError('Both baseline events must be available')
    for name, arm in arms.items():
        for event,r in arm.items():
            exclude = {'phase_policy'}
            for key,value in r['config'].items():
                if key not in exclude and value != base[event]['config'][key]:
                    raise ValueError(f'Mismatched {name}, {event}, {key}')
    scores = {name: dict(mean_mae=mean(r['mae'] for r in arm.values()),
                         mean_early_mae=mean(r['early_mae'] for r in arm.values()))
              for name, arm in arms.items() if set(arm) == set(EVENTS)}
    rank = sorted(scores, key=lambda name:scores[name]['mean_mae'])
    write(folder / 'comparison.json', dict(ranking=rank,scores=scores,runs=arms))
    return base


def plot(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.interpolate import PchipInterpolator

    result = json.loads((folder / 'comparison.json').read_text(encoding='utf-8'))
    best = result['ranking'][0]
    names = ('Lego parenting letter', 'Putin motorcade image post')
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.2), layout='constrained')
    for i, (ax, event, title) in enumerate(zip(axes, EVENTS, names), 1):
        def curves(arm):
            with (folder / f'run-{i}-{arm}' / 'curves.csv').open(encoding='utf-8', newline='') as source:
                return [r for r in csv.DictReader(source) if int(r['minute']) % 3 == 0]
        reference = curves('manual')
        x = [int(r['minute']) for r in reference]
        dense = np.linspace(0, 90, 361)
        for label, color, values in (
            ('Twitter15 reference', '#263646', [int(r['real_scale']) for r in reference]),
            ('Manual phased prompt', '#a16125', [int(r['sim_scale']) for r in reference]),
            (f'Best candidate ({best})', '#007c85', [int(r['sim_scale']) for r in curves(best)]),
        )[:2 if best == 'manual' else 3]:
            ax.plot(dense, PchipInterpolator(x, values)(dense), color=color, label=label)
            ax.scatter(x, values, s=8, color=color)
        ax.axvline(30, linestyle=':', color='#a1aab3')
        ax.set(title=title, xlabel='Minutes', xlim=(0, 90), xticks=[0, 9, 30, 60, 90], ylim=(0, 600))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Cumulative distinct participants')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle('Twitter15 prompt search with Qwen3.5-4B and 600 agents')
    fig.savefig(folder / 'prompt-search-3min.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--plot', action='store_true')
    p.add_argument('--propose', action='store_true')
    p.add_argument('--model', default='deepseek-v4.1-flash')
    p.add_argument('--env-file', type=Path, default=Path('llm-collective-dynamics/.env'))
    args = p.parse_args()
    base = analyze(args.directory)
    if args.propose:
        propose(args.directory, list(base.values()), args.env_file, args.model)
    if args.plot:
        plot(args.directory)
