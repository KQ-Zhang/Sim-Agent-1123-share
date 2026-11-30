"""Fit personal prompt text to two observed cascades while keeping exposure fixed."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean
from urllib.parse import urlsplit
from urllib.request import Request, build_opener
from urllib.error import HTTPError, URLError
import time

from local_vllm import write
from personal_prompt_optimizer import ROLES, render
from prompt_search import NoRedirect

CASES = {'518870005677826050': 'business announcement', '532275383430041600': 'cultural obituary'}
LABELS = {'518870005677826050': 'HP business split', '532275383430041600': 'Big Bank Hank obituary'}
BASE = Path(__file__).parent / 'runs/personal-prompts-HwbeEsrG'
PHASES = ((0, 3), (3, 9), (9, 30), (30, 90))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def runs(path):
    results = {}
    for row in read(path / 'runs.json'):
        run = path / row['folder']
        cfg = read(run / 'config.json')
        diag = read(run / 'diagnostics.json')
        with (run / 'curves.csv').open(encoding='utf-8', newline='') as src:
            points = [(int(r['minute']), int(r['sim_scale']), int(r['real_scale']))
                      for r in csv.DictReader(src) if int(r['minute']) % 3 == 0]
        assert [x[0] for x in points] == list(range(0, 91, 3))
        assert row['curve_mae'] == mean(abs(s - t) for _, s, t in points)
        assert sum(t['active'] for t in diag) == row['decisions']
        results[(row['event'], row['seed'])] = (cfg, diag, points)
    return results


def verify(reference, candidate, bank=None):
    assert reference.keys() == candidate.keys()
    for key, (cfg, diag, points) in candidate.items():
        ref_cfg, ref_diag, ref_points = reference[key]
        exclude = {'personal_prompt_sha256'}
        assert {k: v for k, v in cfg.items() if k not in exclude} == {
            k: v for k, v in ref_cfg.items() if k not in exclude}
        if bank is not None:
            assert cfg.get('personal_prompt_sha256') == hashlib.sha256(bank.read_bytes()).hexdigest()
        assert [(d['minute'], d['activated'], d['active']) for d in diag] == [
            (d['minute'], d['activated'], d['active']) for d in ref_diag]
        assert [x[2] for x in points] == [x[2] for x in ref_points]


def metrics(data):
    out = {}
    for event, label in CASES.items():
        group = [(d, p) for (ev, _), (_, d, p) in data.items() if ev == event]
        stats = []
        for start, end in PHASES:
            actions = Counter()
            eligible = exposures = real = shortfall = 0
            for diag, pts in group:
                ref = {m: r for m, _, r in pts}
                real += ref[end] - ref[start]
                for t in diag:
                    if start < (m := t['minute']) <= end:
                        actions.update(t['actions']); exposures += t['active']; eligible += t['eligible_exposed']
                        shortfall += max(0, ref[m] - ref[m - 3] - t['active'])
            stats.append(dict(window=[start,end], target_new_per_seed=round(real/len(group),2),
                              decisions=exposures, could_repost=eligible, actions=dict(actions),
                              sum_of_per_round_exposure_shortfalls=shortfall))
        out[label] = dict(curve_mae=mean(abs(s-r) for _, p in group for _,s,r in p),
                          checkpoints={m: [mean(p[m//3][1] for _,p in group), group[0][1][m//3][2]]
                                       for m in (3,9,30,90)}, phases=stats)
    values = [v['curve_mae'] for v in out.values()]
    return dict(mean_mae=mean(values), worst_event_mae=max(values), score=mean(values)+.25*max(values), events=out)


def proposals(out, controls, previous=None, reuse=False, refinement=0):
    from dotenv import load_dotenv
    load_dotenv(Path('llm-collective-dynamics/.env'), override=False)
    api = os.environ['LCD_API_BASE'].rstrip('/')
    parts = urlsplit(api)
    if parts.scheme != 'https' or not parts.netloc or any((parts.username, parts.password, parts.query, parts.fragment)):
        raise ValueError('Optimizer requires an HTTPS API endpoint')
    endpoint = api if api.endswith('/chat/completions') else api+'/chat/completions'
    task = (
        'Optimize personal prompts for a 600-agent, fixed-exposure social simulation. Produce TWO independent '
        'candidate policies as JSON only: {"candidates":[{"shared_guidance":"...", "phase_policy":{"early":"...",'
        '"late":"..."},"roles":{"curator":{"share":"...","creation":"..."},...},"rationale":"..."}, ...]}. '
        'Include the five roles '+', '.join(ROLES)+'. Each role field <= 180 characters, shared_guidance <= 360, '
        'each phase_policy field <= 850. The phase_policy early prompt can distinguish minutes 3–9 from 12–30; '
        'late covers minutes 33–90. These policy texts REPLACE the overly strict shared baseline guidance. '
        'Individual fields are appended to each agent, and each sees own topics, audience and sharing preferences, '
        'the minute, prior exposures, a headline, visible like counts and an opaque author ID. They cannot see '
        'links, historical outcomes, verified audience sizes, or comments. Preserve meaningful heterogeneity, '
        'one legal action only (repost, like, follow or nothing), and autonomous choice; no fake context, event '
        'names, outcome counts, quotas, target rates, random draws or event-specific instructions in any prompt. '
        'Useful action motivations: news utility, community interest, collective remembrance, sharing a milestone '
        'with people who care. Do not equate brief tributes with only private sympathy; do not label every notice '
        'as worth broadcasting. Conversely useful announcements are not automatically broadly relevant. '
        'Creation preferences describe optional writing and may not gate plain reposts. Optimize absolute '
        'cumulative scale together: based on aggregate evidence, reduce early business overreaction if present '
        'and allow timely culturally relevant sharing; avoid using generic novelty as a hard prerequisite, especially '
        'after repeat exposures. Explore different strategies for how relatively uncommon opportunities after minute '
        '9 can convert at a higher rate without blanket forcing or sacrificing the distinction between like and repost. '
        'Exposure is fixed and a slice cannot exceed its opportunity count. Use and extrapolate from the measured '
        'outcomes; if iterating, correct overshoot and preserve what worked. Make the two candidates substantively different.'
    )
    if previous is not None:
        task += ' The first candidate should make a small, targeted revision to the best prior policy; the second can vary the decision framing more broadly. Seek evidence of concrete fit to an actual interest or audience in the first 9 minutes; a generic plausible audience must not suffice, especially for routine company announcements. Do not require extra information beyond the headline for identity-relevant or shared social milestones. At 12–30 minutes moderate the first batch’s broad overshoot whenever present. After 30 minutes let clear enduring usefulness or a socially meaningful milestone be shareable after repeated encounters, and do not make late reposts more stringent than early ones. Shared guidance: use only 1–2 short sentences, with actionable criteria first; do not repeat the inputs or explain how platform actions work.'
    if refinement >= 3:
        task += (' The latest best policy may still front-load both events. Make the early feedback more discriminating: '
                 'compare observed 0–3 and 3–9 separately. Consider using first impression differently from the remaining '
                 '6–9 minute feed deliveries, especially if initial exposure already triggers too much sharing. Then allow a '
                 'new assessment at 12–30; do not ask agents to automatically phase out by minute 9. In the late period, '
                 'clear time-sensitive utility may decay while a community milestone can keep a reason for late sharing; '
                 'an audience should still plausibly care. Do not force anyone to share at any time. Retain a balanced '
                 'default, and use only 1–2 short shared sentences.')
    if refinement >= 4:
        task += (' Read the phase action counts and compare the latest two waves. Both candidates in this final comparison '
                 'should be narrowly edited versions of the latest best, keeping role descriptions and most text stable. '
                 'Prompt wording can overread an obituary as automatically shareable regardless of audience. Correct that in '
                 'minutes 3–9: first ask whether the profile or personal audience gives a concrete reason others care; otherwise '
                 'choose like, even if personally sympathetic. No categories are automatically shareable. Avoid an extra '
                 'source or novelty requirement. Where the business announcement is behind after minute 9, keep clearly '
                 'useful information actionable for relevant audiences and do not downshift to likes solely because the earlier '
                 'wave was busy. Let the usefulness decay naturally after the first 30 minutes. Preserve the case for late, '
                 'community-relevant remembrance. Return a single JSON object containing exactly two candidates, each a direct '
                 'object inside candidates; do not repeat that outer key. Limit shared text to 250 characters.')
    evidence = dict(aggregate_metrics=controls, previous_proposals=previous)
    payload = dict(model='deepseek-v4.1-flash', temperature=.4, max_tokens=16000, thinking={'type':'disabled'}, response_format={'type':'json_object'}, messages=[
        dict(role='system', content=task), dict(role='user', content=json.dumps(evidence, ensure_ascii=False))])
    out.mkdir(exist_ok=True)
    write(out / 'optimizer-input.json', payload)
    if reuse:
        data = parse_proposal((out/'optimizer-output.txt').read_text(encoding='utf-8'))
        save_candidates(out, data)
        return
    request = Request(endpoint,json.dumps(payload).encode(),{
        'Content-Type':'application/json','Authorization':'Bearer '+os.environ['LCD_API_KEY']})
    for attempt in range(3):
        try:
            with build_opener(NoRedirect()).open(request, timeout=100) as response:
                result = json.load(response)
            break
        except (URLError, TimeoutError) as error:
            status = error.code if isinstance(error, HTTPError) else None
            if attempt == 2 or status is not None and status not in (429, 500, 502, 503, 504):
                raise RuntimeError(f'Optimizer request failed: {type(error).__name__}, status={status}') from None
            time.sleep(2 ** attempt)
    choice = result['choices'][0]
    if choice.get('finish_reason') != 'stop':
        raise RuntimeError(f"Incomplete proposal: {choice.get('finish_reason')}, usage={result.get('usage')}")
    (out/'optimizer-output.txt').write_text(choice['message']['content'],encoding='utf-8')
    data = parse_proposal(choice['message']['content'])
    write(out/'optimizer-receipt.json',dict(model=result.get('model'),usage=result.get('usage')))
    save_candidates(out,data)


def parse_proposal(text):
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Some providers restart the outer JSON envelope between the two candidates.
        repaired, n = re.subn(r',\s*\{\s*"candidates"\s*:\s*\[\s*(?=\{\s*"shared_guidance")', ',', text)
        if n != 1:
            raise
        return json.loads(repaired)


def save_candidates(out, data):
    assert len(data['candidates']) == 2
    forbidden = re.compile(r'\b(?:hewlett|packard|hank|sugarhill|hpq|twitter15)\b|518870005677826050|532275383430041600', re.I)
    for i, obj in enumerate(data['candidates'], 1):
        if len(obj['shared_guidance']) > 380:
            # The prompt builder already describes the input and options; keep the final
            # substantive instructions when the optimizer repeats setup at the start.
            rest = obj['shared_guidance']
            while len(rest) > 380 and '. ' in rest:
                rest = rest.split('. ',1)[1]
            obj['shared_guidance'] = rest
        phase = obj['phase_policy']
        if set(phase) != {'early','late'} or any(not isinstance(s,str) or not 0 < len(s) <= 950 for s in phase.values()):
            raise ValueError('Invalid phase policy')
        if set(obj['roles']) != set(ROLES) or not 0 < len(obj['shared_guidance']) <= 380:
            raise ValueError('Invalid shared or role policy')
        for rule in obj['roles'].values():
            if set(rule) != {'share','creation'} or any(not isinstance(s,str) or not 0 < len(s) <= 250 for s in rule.values()):
                raise ValueError('Invalid role rule')
        if forbidden.search(json.dumps({k:v for k,v in obj.items() if k!='rationale'})):
            raise ValueError('Candidate contains a specific event name or ID')
        folder=out/str(i);folder.mkdir()
        write(folder/'policy.json',phase); write(folder/'rules.json',obj); write(folder/'bank.json',render(obj))


def candidates(root):
    return sorted((p for p in root.glob('wave-*/[12]') if (p/'fit/runs.json').exists()), key=lambda p: p.as_posix())


def select(root, status):
    b = runs(BASE/'holdout-baseline'); v3 = runs(BASE/'holdout-personal'); verify(b,v3)
    scores = {'shared':metrics(b),'v3':metrics(v3)}
    options = []
    for p in candidates(root):
        data=runs(p/'fit')
        assert data.keys() == b.keys()
        # The optimizer may change the shared policy text, as well as the personal bank.
        normalized={k:({**cfg,'phase_policy':b[k][0]['phase_policy']},diag,points) for k,(cfg,diag,points) in data.items()}
        assert all(cfg['phase_policy'] == read(p/'policy.json') for cfg,_,_ in data.values())
        verify(b,normalized,p/'bank.json')
        name=p.relative_to(root).as_posix(); scores[name]=metrics(data);options.append((scores[name]['score'],name))
    if not options:
        raise ValueError('No measured proposed prompts')
    winner=min(options)[1]
    write(root/status,dict(winner=winner,fit_seeds=[42,43],score='mean of event MAE + 0.25 * largest event MAE',scores=scores))
    print(winner,[(k,round(v['mean_mae'],3),[round(e['curve_mae'],2) for e in v['events'].values()]) for k,v in scores.items()])
    return scores,winner


def report(root):
    import matplotlib.pyplot as plt
    chosen=read(root/'selection.json')['winner']; p=root/chosen
    b=runs(root/'baseline-fresh'); v3=runs(root/'v3-fresh'); tuned=runs(root/'optimized-fresh');verify(b,v3)
    assert all(c['phase_policy']==read(p/'policy.json') for c,_,_ in tuned.values())
    normalized={k:({**cfg,'phase_policy':b[k][0]['phase_policy']},diag,pts) for k,(cfg,diag,pts) in tuned.items()}
    verify(b,normalized,p/'bank.json')
    scores={k:metrics(v) for k,v in [('shared',b),('v3',v3),('optimized',tuned)]}
    write(root/'comparison.json',dict(selection=read(root/'selection.json'),check_seeds=[44,45],retest=scores))
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,(event, title) in zip(axes,LABELS.items()):
        ref=next(p for (ev,_),(_,_,p) in b.items() if ev==event)
        ts=[m for m,_,_ in ref];ax.plot(ts,[r for _,_,r in ref],color='#202f40',lw=2.6,label='Twitter15 reference')
        for data,label,color in [(b,'Shared baseline','#a46128'),(v3,'Personalized V3','#8590a0'),(tuned,'Optimized prompts','#007f86')]:
            ys=[[s for _,s,_ in p] for (ev,_),(_,_,p) in data.items() if ev==event]
            ax.plot(ts,list(map(mean,zip(*ys))),lw=2.1,color=color,label=label)
            ax.fill_between(ts,list(map(min,zip(*ys))),list(map(max,zip(*ys))),color=color,alpha=.1)
        ax.set(title=title,xlabel='Simulation minute',xlim=(0,90),ylim=(0,None),xticks=[0,9,30,60,90]);ax.grid(alpha=.25)
    axes[0].set_ylabel('Cumulative distinct participants')
    fig.suptitle('Prompt calibration on the same events: two new seeds')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.07,1,.96));fig.savefig(root/'two-curve-retest.png',dpi=170)
    print([(k,round(v['mean_mae'],3),[round(e['curve_mae'],2) for e in v['events'].values()]) for k,v in scores.items()])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('action',choices=['first','refine','refine-again','refine-final','select','report'])
    parser.add_argument('--reuse-proposal', action='store_true')
    args=parser.parse_args();root=args.root
    if args.action=='first':
        root.mkdir(exist_ok=True,parents=True)
        proposals(root/'wave-1',{'shared':metrics(runs(BASE/'holdout-baseline')),'v3':metrics(runs(BASE/'holdout-personal'))},reuse=args.reuse_proposal)
    elif args.action in ('refine','refine-again','refine-final'):
        wave={'refine':2,'refine-again':3,'refine-final':4}[args.action]
        scores,winner=select(root,f'selection-before-wave-{wave}.json')
        previous={p.relative_to(root).as_posix():read(p/'rules.json') for p in candidates(root)}
        if wave >= 4:
            # The latest full curves are sufficient for a local edit to the best policy.
            previous={k:v for k,v in previous.items() if k == winner or k.startswith('wave-2') or k.startswith('wave-3')}
        proposals(root/f'wave-{wave}',scores,dict(best=winner,by_candidate=previous),
                  reuse=args.reuse_proposal,refinement=wave)
    elif args.action=='select':
        select(root,'selection.json')
    else:
        report(root)
