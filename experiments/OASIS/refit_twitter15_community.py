"""Calibrate the frozen community on 12 cases, then evaluate a disjoint Twitter15 panel."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener

from evaluate_frozen_twitter15 import EXPOSURE, SLOTS, digest, exposure_ceiling, read
from fit_checkpoints import run_one, wait_ready, write
from run_api import TOPICS_FILE, twitter15_reference

PHASES = ((0, 3), (3, 9), (9, 30), (30, 90))
NEAR_DUPLICATES = re.compile(r'charlie\s*hebdo|jesuischarlie|banksy|mojang|minecraft|paul\s+walker|talking\s+angela|big\s+bank\s+hank|sugarhill|hewlett|\$hpq|marlboro|ahmed\s+abdi\s+godane|goliath\s+birdeater|putin.{0,80}motorcade|ebola|amazon.{0,45}(?:store|nyc|new york)|tesla.{0,75}(?:nevada|gigafactory)|lego.{0,50}(?:letter|parents)|(?:pope.{0,70}(?:dog|hound|animal)|(?:dog|hound|animal).{0,70}pope)|(?:abandoned.{0,70}(?:train station|suitcase)|train station.{0,70}suitcase)|guinness|beer.flavou?red latte|fanged deer|tardy.{0,45}(?:oregon|school)|oregon.{0,45}tardy', re.I)


def plan(root, old, archive):
    before = read(old)
    excluded = set(before['excluded_event_ids']) | {case['event'] for case in before['cases']}
    choices = defaultdict(list)
    with TOPICS_FILE.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            if row['source'] != 'twitter15' or row['id'] in excluded or NEAR_DUPLICATES.search(row['source_tweet']):
                continue
            e = row['id']
            ref, tree = twitter15_reference(archive, e, 90)
            size = ref['scale'][90]
            key = (row['topic_category'], 'small' if size <= 190 else 'medium' if size <= 285 else 'large')
            choices[key].append(dict(event=e, category=key[0], size_bin=key[1], caption=row['source_tweet'],
                                     truth_label=row['label'], reference=ref['scale'][::3],
                                     reference_sha256=hashlib.sha256(tree).hexdigest()))
    cases = []
    used = set()
    selected_slots = []
    pending = []
    seen_story=set()
    def story(case):
        return 'iphone-6-bend' if re.search(r'iphone\s*6.{0,70}bend',case['caption'],re.I) else case['event']
    def rank(c):
        return hashlib.sha256(('twitter15-refit-20261128:' + c['event']).encode()).hexdigest()
    for slot in SLOTS:
        eligible=[c for c in choices[slot] if story(c) not in seen_story]
        if eligible:
            case = min(eligible, key=rank)
            cases.append(case); used.add(case['event']); seen_story.add(story(case)); selected_slots.append(slot)
        else:
            pending.append(slot)
    for slot in pending:
        pool = [c for (topic,size), group in choices.items() if size==slot[1] for c in group if c['event'] not in used and story(c) not in seen_story]
        by_topic = Counter(c['category'] for c in cases)
        case = min(pool, key=lambda c: (by_topic[c['category']], rank(c)))
        cases.append(case); used.add(case['event']); seen_story.add(story(case)); selected_slots.append((case['category'],case['size_bin']))
    print('Empty strata (substituted same-size events):', pending, flush=True)
    assert not excluded.intersection(c['event'] for c in cases) and len(cases)==12
    root.mkdir(parents=True, exist_ok=True)
    test = root/'test-manifest.json'
    if test.exists():
        raise FileExistsError(test)
    write(root/'train-manifest.json', before)
    write(test, dict(cases=cases, seeds=[46,47], prior_event_ids=sorted(excluded), same_story_filters=NEAR_DUPLICATES.pattern,
                     method='same topic and size strata when available; deterministic same-size, under-represented-topic replacement for empty strata',
                     empty_slots=pending, selected_slots=selected_slots,
                     source_manifest_sha256=digest(old)))
    print([(c['event'], c['category'], c['reference'][-1]) for c in cases], flush=True)


def simulate(args):
    cases = read(args.manifest)['cases']
    if args.bank_sha and digest(args.bank)!=args.bank_sha:
        raise ValueError('Prompt bank hash differs from the frozen receipt')
    if args.policy_sha and digest(args.policy)!=args.policy_sha:
        raise ValueError('Phase policy hash differs from the frozen receipt')
    args.output.mkdir()
    args.personal_prompt_bank = args.bank
    wait_ready(args.ports)
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in args.seeds:
            for i in range(0,len(cases),2):
                futures = [pool.submit(run_one,args,f'seed-{seed}',c['event'],EXPOSURE,90,seed) for c in cases[i:i+2]]
                for f in futures:
                    row=f.result(); row['seed']=seed; rows.append(row)
                    print(f"{args.output} {seed} {row['event']}: MAE {row['curve_mae']:.2f}, final {row['checkpoints'][90]}",flush=True)
                write(args.output/'runs.json',rows)


def load(folder, manifest, seeds, arm=None, pins=None):
    cases={row['event']:row for row in read(manifest)['cases']}
    res={}
    for row in read(folder/'runs.json'):
        if row['seed'] not in seeds or arm is not None and row.get('arm') != arm:
            continue
        event=row['event'];case=cases[event];p=folder/row['folder'];cfg=read(p/'config.json');d=read(p/'diagnostics.json')
        with (p/'curves.csv').open(encoding='utf-8',newline='') as f:
            pts=[(int(r['minute']),int(r['sim_scale']),int(r['real_scale'])) for r in csv.DictReader(f) if int(r['minute'])%3==0]
        assert [m for m,_,_ in pts]==list(range(0,91,3))
        assert [v[2] for v in pts]==case['reference']
        assert cfg['input_sha256'][f'twitter15/tree/{event}.txt']==case['reference_sha256']
        assert cfg['source_id']==event and cfg['seed']==row['seed'] and cfg['users']==600 and cfg['temperature']==.4
        assert cfg['exposure_probabilities']==list(EXPOSURE)
        if pins is not None:
            assert cfg['personal_prompt_sha256']==pins[0] and cfg['phase_policy']==pins[1]
        exposures,ceiling=exposure_ceiling(cfg)
        assert exposures==[x['active'] for x in d] and sum(exposures)==row['decisions']
        mae=mean(abs(s-r) for _,s,r in pts);assert mae==row['curve_mae']
        k=(event,row['seed']);assert k not in res
        res[k]=dict(config=cfg,diag=d,sim=[p[1] for p in pts],ref=case['reference'],case=case,mae=mae,ceiling=ceiling)
    assert set(res)=={(e,s) for e in cases for s in seeds}
    return res


def paired(a,b):
    assert a.keys()==b.keys()
    excluded={'personal_prompt_sha256','phase_policy'}
    for k in a:
        x,y=a[k],b[k]
        assert {k:v for k,v in x['config'].items() if k not in excluded}=={k:v for k,v in y['config'].items() if k not in excluded}
        assert [(d['active'],d['activated']) for d in x['diag']]==[(d['active'],d['activated']) for d in y['diag']]


def summarize(runs):
    groups=defaultdict(list)
    for (e,_),r in runs.items(): groups[e].append(r)
    by_event=[]
    for e,rows in groups.items():
        ref=rows[0]['ref'];case=rows[0]['case']
        phases=[]
        for a,b in PHASES:
            traces=[d for row in rows for d in row['diag'] if a<d['minute']<=b]
            counts=sum((Counter(d['actions']) for d in traces),Counter())
            n=len(rows)
            phases.append(dict(window=[a,b], actual_new=ref[b//3]-ref[a//3],
                               sim_new=round(counts['repost']/n,2), exposure=round(sum(d['active'] for d in traces)/n,2),
                               eligible=round(sum(d['eligible_exposed'] for d in traces)/n,2),
                               likes=round(counts['like_post']/n,2), skips=round(counts['do_nothing']/n,2)))
        by_event.append(dict(event=e,category=case['category'],size_bin=case['size_bin'],mae=mean(r['mae'] for r in rows),
                             ref_90=ref[-1], avg_90=mean(r['sim'][-1] for r in rows),
                             actual=[ref[i//3] for i in (3,9,30,90)],
                             simulated=[mean(r['sim'][i//3] for r in rows) for i in (3,9,30,90)],phases=phases,
                             per_seed_mae={str(r['config']['seed']):r['mae'] for r in rows}))
    by_size={a:mean(r['mae'] for r in by_event if r['size_bin']==a) for a in ('small','medium','large')}
    return dict(mean_mae=mean(r['mae'] for r in by_event),
                final_mae=mean(abs(r['sim'][-1]-r['ref'][-1]) for r in runs.values()),
                final_bias=mean(r['sim'][-1]-r['ref'][-1] for r in runs.values()),
                largest_group_mae=max(by_size.values()),by_size=by_size,by_event=by_event)


def candidates(root):
    return sorted(p for p in root.glob('wave-*/[12]') if (p/'fit/runs.json').is_file())


def baseline_pins(root):
    return digest(root/'baseline-bank.json'),read(root/'baseline-policy.json')


def training_scores(root, previous, seeds=(44,)):
    manifest=root/'train-manifest.json'
    control=load(previous,manifest,seeds,arm='frozen',pins=baseline_pins(root))
    scores={'frozen':summarize(control)}
    for p in candidates(root):
        trial=load(p/'fit',manifest,seeds,pins=(digest(p/'bank.json'),read(p/'policy.json')))
        paired(control,trial);scores[p.relative_to(root).as_posix()]=summarize(trial)
    return scores


def proposal(root, previous, wave):
    from dotenv import load_dotenv
    from personal_prompt_optimizer import ROLES, render
    from prompt_search import NoRedirect
    from calibrate_two_curve_prompts import parse_proposal
    scores=training_scores(root,previous)
    ranking=sorted(scores,key=lambda k:scores[k]['mean_mae'])
    before={'phase_policy':read(root/'baseline-policy.json'), **read(root/'baseline-rules.json')}
    original_agents=read(root/'baseline-bank.json')['agents']
    policies={'frozen':before}
    for p in candidates(root): policies[p.relative_to(root).as_posix()]=read(p/'rules.json')
    event_map={r['event']:f'T{i+1:02d}' for i,r in enumerate(scores['frozen']['by_event'])}
    for s in scores.values():
        for r in s['by_event']: r['event']=event_map[r['event']]
    if wave>1:
        controls={k:scores[k] for k in ranking[:2]}
        controls['frozen']=scores['frozen']
    else:
        controls=scores
    task=(
        'You optimize prompts for simulated Twitter users, judging one available action letter: repost, like, follow or no action. '
        'Propose EXACTLY two compact candidate policy objects in a single JSON envelope {"candidates":[{...},{...}]}. '
        'Each object has shared_guidance (<=300 chars), phase_policy (keys early and late, each <=850 chars), '
        'roles (five keys '+', '.join(ROLES)+', each role has share and creation, each <=170 chars), and rationale. '
        'Keep the same fixed population, agent preferences, exposure, ranking, and one-repost limit; modify only the prompt text. '
        'Agents can see their own profile, their personal audience and content preferences, a headline, displayed author id/likes, '
        'minute and prior_feed_exposures. They cannot see any URL destination, user counts, audience demographics, verified facts, '
        'post replies or true propagation curves. Do not invent signals. They autonomously choose a legal option. '
        'The measured baseline broadly underestimates final size, often after minute 9. Yet some entertainment or social events '
        'can already overshoot before minute 9. Use the provided phase and event data to avoid a global early boost. '
        'Try different early controls and allow plausible sharing after minute 9; value suitable utility, curiosity, warning, '
        'community conversation or remembrance. Repetition may clarify context but is neither proof nor a reason alone. '
        'At least ONE candidate should preserve the best early behavior conservatively, and focus its changes on minutes 12–30 '
        'and after minute 30 (shared early/late boundary is minute 30; split early in the prompt if needed). '
        'The other candidate can alter how the agent trades off concrete audience fit against the benefit of forwarding. '
        'Role differences should remain meaningful; creativity is optional and never gates a plain repost. '
        'No tweet names, identifiers, event types to share automatically, target counts, quotas or hard-coded actions in prompts. '
        'Use plain English; output compact valid JSON only. Judging metric is mean absolute cumulative error over 3-minute ticks.'
    )
    if wave>1:
        task += (' This is a refinement. Each agent only sees this one event, possibly repeatedly. '
                 'The program uses early for ALL minutes from 3 to 30 inclusive; use an explicit `Minutes 3-9:` '
                 'paragraph followed by `Minutes 12-30:` INSIDE the early string. The late string must only '
                 'contain `Minutes 33-90:`. The previous proposals mistakenly put the 12-30 instructions in late, '
                 'which was invisible to the agent when needed. Make the mid-period action criteria explicit and '
                 'moderately more permissive if there is a clear reason to pass it along, particularly on a first '
                 'encounter at those minutes. Use these exact ASCII window tags. Compare observed 0-3 and 3-9 '
                 'separately; many events need a better first-round response but slower uptake immediately after. '
                 'Otherwise preserve the role and audience weighing that worked. Keep both policy edits concise.')
    load_dotenv(Path('llm-collective-dynamics/.env'),override=False)
    base=os.environ['LCD_API_BASE'].rstrip('/');url=urlsplit(base)
    if url.scheme!='https' or not url.netloc or any((url.username,url.password,url.query,url.fragment)):
        raise ValueError('HTTPS optimizer required')
    body=dict(model='deepseek-v4.1-flash',temperature=.4,max_tokens=16000,thinking={'type':'disabled'},
              response_format={'type':'json_object'},messages=[dict(role='system',content=task),
              dict(role='user',content=json.dumps(dict(training_only=controls,policy_text={k:policies[k] for k in controls})))])
    output=root/f'wave-{wave}';output.mkdir(exist_ok=True);write(output/'optimizer-input.json',body)
    req=Request(base if base.endswith('/chat/completions') else base+'/chat/completions',json.dumps(body).encode(),
                {'Content-Type':'application/json','Authorization':'Bearer '+os.environ['LCD_API_KEY']})
    for attempt in range(3):
        try:
            with build_opener(NoRedirect()).open(req,timeout=90) as f: result=json.load(f)
            choice=result['choices'][0]
            if choice.get('finish_reason') != 'stop': raise ValueError('Incomplete response')
            text=choice['message']['content'];(output/f'optimizer-output-{attempt+1}.txt').write_text(text,encoding='utf-8')
            parsed=parse_proposal(text)
            assert len(parsed['candidates'])==2
            built=[]
            for i,obj in enumerate(parsed['candidates']):
                shared=obj['shared_guidance'];phase=obj['phase_policy'];rules=obj['roles']
                while len(shared)>380 and '. ' in shared: shared=shared.split('. ',1)[1]
                assert 0<len(shared)<=380 and set(phase)=={'early','late'}
                assert all(isinstance(s,str) and 0<len(s)<=950 for s in phase.values())
                if wave>1:
                    pattern=lambda a,b: rf'\b{a}\s*[-–—]\s*{b}\s*:'
                    assert all(re.search(pattern(a,b),phase['early']) for a,b in ((3,9),(12,30)))
                    assert re.search(pattern(33,90),phase['late']) and not re.search(pattern(12,30),phase['late'])
                    if i==0:
                        # Restrict one mutation to the mid/late instructions; keep the
                        # old early, shared and personal-role language as a control.
                        middle=re.search(r'Minutes\s+12\s*[-–—]\s*30\s*:',phase['early'],re.I)
                        old_mid=re.search(r'Minutes\s+12\s*[-–—]\s*30\s*:',before['phase_policy']['early'],re.I)
                        assert middle and old_mid
                        phase['early']=before['phase_policy']['early'][:old_mid.start()]+phase['early'][middle.start():]
                        assert len(phase['early'])<=950
                        obj['shared_guidance']=shared=before['shared_guidance']
                        obj['roles']=rules=before['roles']
                        obj['rationale']+=' The runner preserves the previous early, shared, and personal-role wording in this candidate.'
                assert set(rules)==set(ROLES)
                assert all(set(r)=={'share','creation'} and all(isinstance(s,str) and 0<len(s)<=250 for s in r.values()) for r in rules.values())
                obj['shared_guidance']=shared
                assert not NEAR_DUPLICATES.search(json.dumps([shared,phase,rules]))
                bank=render(obj)
                assert [(a['agent'],a['role'],a['preferences']) for a in bank['agents']] == [
                    (a['agent'],a['role'],a['preferences']) for a in original_agents]
                built.append((obj,phase,bank))
            break
        except (URLError,TimeoutError,ValueError,KeyError,AssertionError) as error:
            code=error.code if isinstance(error,HTTPError) else None
            if attempt==2 or code is not None and code not in (429,500,502,503,504):
                raise RuntimeError(f'Optimizer did not return a usable proposal: {type(error).__name__}; status={code}') from None
            time.sleep(2**attempt)
    write(output/'optimizer-receipt.json',dict(model=result.get('model'),usage=result.get('usage')))
    for i,(obj,phase,bank) in enumerate(built,1):
        folder=output/str(i);folder.mkdir()
        write(folder/'rules.json',obj);write(folder/'policy.json',phase);write(folder/'bank.json',bank)
    print('Training scores',[(k,round(scores[k]['mean_mae'],2)) for k in ranking],flush=True)


def select(root, previous):
    scores=training_scores(root,previous)
    key=min((k for k in scores if k!='frozen'),key=lambda k:scores[k]['mean_mae'])
    p=root/key
    write(root/'selection.json',dict(candidate=key,bank_sha=digest(p/'bank.json'),policy_sha=digest(p/'policy.json'),
                                    screen_seeds=[44],test_manifest_sha=digest(root/'test-manifest.json'),scores=scores))
    print('Selected:',key,[(k,round(v['mean_mae'],2)) for k,v in scores.items()],flush=True)


def report(root,previous):
    import matplotlib.pyplot as plt
    sel=read(root/'selection.json');choice=root/sel['candidate'];m=root/'test-manifest.json'
    assert digest(m)==sel['test_manifest_sha'] and digest(choice/'policy.json')==sel['policy_sha'] and digest(choice/'bank.json')==sel['bank_sha']
    pins=(sel['bank_sha'],read(choice/'policy.json'))
    base=load(root/'test-frozen',m,(46,47),pins=baseline_pins(root))
    new=load(root/'test-refit',m,(46,47),pins=pins);paired(base,new)
    train_old=load(previous,root/'train-manifest.json',(45,),arm='frozen',pins=baseline_pins(root))
    train_new=load(root/'train-recheck',root/'train-manifest.json',(45,),pins=pins);paired(train_old,train_new)
    stats={'frozen':summarize(base),'refit':summarize(new)};A=stats['frozen']['by_event'];B=stats['refit']['by_event']
    assert [r['event'] for r in A]==[r['event'] for r in B]
    pairs=[dict(event=r['event'],category=r['category'],size_bin=r['size_bin'],delta=s['mae']-r['mae'],
                frozen_mae=r['mae'],refit_mae=s['mae'],reference_90=r['ref_90'],frozen_90=r['avg_90'],refit_90=s['avg_90']) for r,s in zip(A,B)]
    final=dict(selection=sel,train_recheck_45={'frozen':summarize(train_old),'refit':summarize(train_new)},
               test_seeds=[46,47],test_stats=stats,test_pairs=pairs,test_improved=sum(r['delta']<0 for r in pairs),
               test_tied=sum(r['delta']==0 for r in pairs),test_ceiling={s:next(v['ceiling'][-1] for (e,i),v in new.items() if i==s) for s in (46,47)})
    mdata=read(m)['cases']
    initial_offset={c['event']:c['reference'][0] for c in mdata if c['reference'][0]!=1}
    final['reference_initial_offsets']=initial_offset
    if initial_offset:
        final['sensitivity_without_initial_offset']={arm:mean(r['mae'] for r in v['by_event'] if r['event'] not in initial_offset) for arm,v in stats.items()}
    write(root/'comparison.json',final)
    ymax=max(max(r['sim'][-1] for r in list(base.values())+list(new.values())),max(c['reference'][-1] for c in mdata))
    with (root/'test-per-event.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=[*pairs[0],'caption']);w.writeheader()
        for pair,c in zip(pairs,mdata): w.writerow({**pair,'caption':c['caption']})
    fig,ax=plt.subplots(4,3,figsize=(13,11),sharex=True,sharey=True)
    xs=list(range(0,91,3))
    for i,(a,case,pair) in enumerate(zip(ax.flat,mdata,pairs),1):
        a.plot(xs,case['reference'],label='Real Twitter15 cascade',color='#253449',lw=2.1)
        for color,label,items in [('#a36030','Previous frozen community',base),('#008386','Refit community',new)]:
            ys=[items[(case['event'],s)]['sim'] for s in (46,47)];a.plot(xs,list(map(mean,zip(*ys))),color=color,label=label,lw=1.9)
            a.fill_between(xs,list(map(min,zip(*ys))),list(map(max,zip(*ys))),color=color,alpha=.12)
        a.set(xlim=(0,90),ylim=(0,ymax*1.05),xticks=(0,9,30,60,90));a.grid(alpha=.2)
        a.set_title(f"{i:02d}  {case['category']} · {case['size_bin']} | ΔMAE {pair['delta']:+.1f}",fontsize=10)
    h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.014),ncol=3,frameon=False)
    fig.supxlabel('Minutes',y=.057);fig.supylabel('Cumulative distinct participants',x=.013)
    fig.suptitle('Prompt refit evaluated on 12 new Twitter15 events',fontsize=15)
    fig.tight_layout(rect=(.035,.075,1,.956)); fig.savefig(root/'holdout-curves.png',dpi=155)
    print('Recheck:',[(k,v['mean_mae']) for k,v in final['train_recheck_45'].items()])
    print('Holdout:',[(k,v['mean_mae'],v['final_mae']) for k,v in stats.items()], 'improved',final['test_improved'])


if __name__=='__main__':
    argp=argparse.ArgumentParser(description=__doc__);sub=argp.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('plan');p.add_argument('root',type=Path);p.add_argument('old',type=Path);p.add_argument('archive',type=Path)
    p=sub.add_parser('run');p.add_argument('output',type=Path);p.add_argument('manifest',type=Path)
    p.add_argument('--bank',type=Path,required=True);p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--bank-sha');p.add_argument('--policy-sha');p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--ports',type=int,nargs=2,default=[18531,18532])
    for mode in ('propose','select','report'):
        p=sub.add_parser(mode);p.add_argument('root',type=Path);p.add_argument('previous',type=Path)
        if mode=='propose':p.add_argument('wave',type=int,choices=(1,2))
    a=argp.parse_args()
    if a.mode=='plan':plan(a.root,a.old,a.archive)
    elif a.mode=='run':simulate(a)
    elif a.mode=='propose':proposal(a.root,a.previous,a.wave)
    elif a.mode=='select':select(a.root,a.previous)
    else:report(a.root,a.previous)
