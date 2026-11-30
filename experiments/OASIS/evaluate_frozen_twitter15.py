"""Run paired out-of-event Twitter15 evaluation without changing the fixed community."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, median

from fit_checkpoints import run_one, wait_ready, write
from run_api import TOPICS_FILE, twitter15_reference

SLOTS = (
    ('Business','small'), ('Business','large'), ('Education','small'),
    ('Entertainment','small'), ('Entertainment','large'), ('Health','medium'),
    ('Natural Disasters','large'), ('Others','medium'), ('Politics','medium'),
    ('Science & Technology','large'), ('Terrorism & War','medium'), ('Urban Legends','small'),
)
EXCLUDED = ('507242819623587841', '518870005677826050', '520284654755381249',
            '521821037726797824', '524586367456919552', '532106726539939841',
            '532275383430041600', '536962520477470720')
SEEDS = (44,45)
EXPOSURE = (.662,.16,.09)
ARMS = ('shared','frozen')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def plan(args):
    with TOPICS_FILE.open(encoding='utf-8', newline='') as src:
        rows = [r for r in csv.DictReader(src) if r['source']=='twitter15' and r['id'] not in EXCLUDED]
    groups = {slot: [] for slot in SLOTS}
    for row in rows:
        e = row['id']
        ref, tree = twitter15_reference(args.archive,e,90)
        size = ref['scale'][90]
        bucket = 'small' if size<=190 else 'medium' if size<=285 else 'large'
        key = (row['topic_category'],bucket)
        if key in groups:
            groups[key].append(dict(event=e, category=key[0], size_bin=key[1],
                                   truth_label=row['label'], caption=row['source_tweet'],
                                   reference=[ref['scale'][m] for m in range(0,91,3)],
                                   reference_sha256=hashlib.sha256(tree).hexdigest()))
    cases=[]
    for key in SLOTS:
        rank=lambda row: hashlib.sha256(f"frozen-twitter15-v1:{row['event']}".encode()).hexdigest()
        cases.append(min(groups[key],key=rank))
    pins={k:digest(getattr(args,k)) for k in ('bank','frozen_policy','shared_policy')}
    obj=dict(cases=cases, eligible_topics=len(rows), excluded_event_ids=EXCLUDED, seeds=SEEDS,
             exposure_probabilities=EXPOSURE, arms=ARMS, fingerprints=pins, minutes=90,
             method='one hash-ranked event per specified topic and predeclared 90 min size stratum; '
                    'four small (<=190), four medium (191..285), four large (>285); no simulated results used')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    write(args.output,obj)
    print([(r['event'],r['category'],r['reference'][-1]) for r in cases],flush=True)


def run(args):
    manifest=read(args.manifest)
    for key,val in manifest['fingerprints'].items():
        if digest(getattr(args,key))!=val:
            raise ValueError(f'Frozen input mismatch: {key}')
    assert manifest['seeds']==list(SEEDS) and manifest['exposure_probabilities']==list(EXPOSURE)
    args.output.mkdir()
    wait_ready(args.ports)
    items=[]
    events=[r['event'] for r in manifest['cases']]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in SEEDS:
            for arm in ARMS:
                args.policy=args.frozen_policy if arm=='frozen' else args.shared_policy
                args.personal_prompt_bank=args.bank if arm=='frozen' else None
                for idx in range(0,len(events),2):
                    futures=[pool.submit(run_one,args,f'{arm}-{seed}',e,EXPOSURE,90,seed)
                             for e in events[idx:idx+2]]
                    for f in futures:
                        row=f.result();row.update(arm=arm,seed=seed);items.append(row)
                        print(f"{len(items)}/{len(events)*len(ARMS)*len(SEEDS)} {arm} {seed} {row['event']}: "
                              f"MAE {row['curve_mae']:.2f}; 90 min {row['checkpoints'][90]}", flush=True)
                    write(args.output/'runs.json',items)


def exposure_ceiling(cfg):
    """Best possible cumulative count if every newly exposed account immediately reposts."""
    seed = cfg['seed']
    active = random.Random(seed)
    exposed = random.Random(f'exposure:{seed}')
    seen = {32}
    counts, ceiling = [], [len(seen)]
    for minute in range(3, 91, 3):
        a = cfg['early_activation'] if minute <= cfg['early_minutes'] else cfg['activation_probability']
        e = cfg['exposure_probabilities'][0 if minute <= 9 else 1 if minute <= 30 else 2]
        current = {i for i in range(cfg['users']) if active.random() < a and exposed.random() < e}
        seen.update(current)
        counts.append(len(current))
        ceiling.append(len(seen))
    return counts, ceiling


def analyze(root, manifest_file):
    import matplotlib.pyplot as plt
    plan=read(manifest_file); cases=plan['cases']; ids=[r['event'] for r in cases]
    receipt=read(root/'runs.json'); found={}
    mins=list(range(0,91,3)); ceilings={}
    for row in receipt:
        key=(row['event'],row['seed'],row['arm']);assert key not in found
        folder=root/row['folder'];cfg=read(folder/'config.json'); diag=read(folder/'diagnostics.json')
        with (folder/'curves.csv').open(encoding='utf-8', newline='') as src:
            pts=[(int(x['minute']),int(x['sim_scale']),int(x['real_scale'])) for x in csv.DictReader(src)
                 if int(x['minute']) % 3 == 0]
        assert [m for m,_,_ in pts]==mins and len(diag)==30 and all(x['minute']==m for x,m in zip(diag,mins[1:]))
        assert cfg['source_id']==key[0] and cfg['seed']==key[1] and cfg['users']==600 and cfg['temperature']==.4
        assert cfg['exposure_probabilities']==list(EXPOSURE)
        exposures, ceiling = exposure_ceiling(cfg)
        assert exposures==[x['active'] for x in diag] and sum(exposures)==row['decisions']
        assert cfg['seed'] not in ceilings or ceilings[cfg['seed']]==ceiling
        ceilings[cfg['seed']]=ceiling
        found[key]=(cfg,diag,[s for _,s,_ in pts],[t for _,_,t in pts],row)
    assert set(found)=={(e,s,a) for e in ids for s in SEEDS for a in ARMS}
    summaries=[]
    for case in cases:
        event=case['event']; ref=case['reference'];out={}
        for seed in SEEDS:
            c,d,_,t,_=found[(event,seed,'shared')];f,g,_,u,_=found[(event,seed,'frozen')]
            assert t==u==ref and c['input_sha256'][f'twitter15/tree/{event}.txt']==case['reference_sha256']
            ignore={'phase_policy','personal_prompt_sha256'}
            assert {k:v for k,v in c.items() if k not in ignore}=={k:v for k,v in f.items() if k not in ignore}
            assert 'personal_prompt_sha256' not in c and f['personal_prompt_sha256']==plan['fingerprints']['bank']
            assert [(x['active'],x['activated']) for x in d]==[(x['active'],x['activated']) for x in g]
        for arm in ARMS:
            vals=[found[(event,s,arm)] for s in SEEDS]
            errors=[mean(abs(a-b) for a,b in zip(v[2],ref)) for v in vals]
            assert errors==[v[4]['curve_mae'] for v in vals]
            out[arm]=dict(mae=mean(errors),per_seed_mae=errors,
                          checkpoints={t:mean(v[2][t//3] for v in vals) for t in (3,9,30,90)},
                          final_signed_bias=mean(v[2][-1]-ref[-1] for v in vals))
        summaries.append(dict(**{k:v for k,v in case.items() if k!='reference'},target={t:ref[t//3] for t in (3,9,30,90)},
                              paired_difference=out['frozen']['mae']-out['shared']['mae'],**out))
    stats={}
    for arm in ARMS:
        stats[arm]=dict(macro_mae=mean(s[arm]['mae'] for s in summaries),median_mae=median(s[arm]['mae'] for s in summaries),
                        final_mae=mean(abs(found[(c['event'],seed,arm)][2][-1]-c['reference'][-1]) for c in cases for seed in SEEDS),
                        final_bias=mean(s[arm]['final_signed_bias'] for s in summaries),
                        scale_normalized_mae=mean(s[arm]['mae']/s['target'][90] for s in summaries))
    by_size = {size: {arm: mean(row[arm]['mae'] for row in summaries if row['size_bin']==size)
                      for arm in ARMS} for size in ('small','medium','large')}
    summary=dict(seeds=SEEDS,events=len(ids),runs=len(receipt),stats=stats,by_event=summaries,by_size=by_size,
                 exposure_ceiling_90_by_seed={s:c[-1] for s,c in ceilings.items()},
                 events_above_both_ceiling=[e['event'] for e in cases if e['reference'][-1]>max(c[-1] for c in ceilings.values())],
                 improved=sum(s['paired_difference']<0 for s in summaries),worse=sum(s['paired_difference']>0 for s in summaries),
                 tied=sum(s['paired_difference']==0 for s in summaries))
    write(root/'comparison.json',summary)
    with (root/'per-event.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['event','category','size_bin','reference_90','shared_90','frozen_90','shared_curve_mae','frozen_curve_mae','difference','caption'])
        for r in summaries:
            w.writerow([r['event'],r['category'],r['size_bin'],r['target'][90],r['shared']['checkpoints'][90],r['frozen']['checkpoints'][90],
                        round(r['shared']['mae'],2),round(r['frozen']['mae'],2),round(r['paired_difference'],2),r['caption']])
    y_max = max(max(p[2][-1] for p in found.values()), max(e['reference'][-1] for e in cases))
    fig,axs=plt.subplots(4,3,figsize=(13,11.5),sharex=True,sharey=True)
    for i,(ax,case,sm) in enumerate(zip(axs.flat,cases,summaries),1):
        e=case['event']; ax.plot(mins,case['reference'],color='#233447',lw=2.25,label='Twitter15 reference')
        for arm,label,color in [('shared','Shared baseline','#ac6a31'),('frozen','Frozen personalized','#008186')]:
            ys=[found[(e,seed,arm)][2] for seed in SEEDS]
            ax.plot(mins,list(map(mean,zip(*ys))),color=color,lw=1.8,label=label)
            ax.fill_between(mins,list(map(min,zip(*ys))),list(map(max,zip(*ys))),color=color,alpha=.12)
        ax.set(title=f"{i:02d}  {case['category']} · {case['size_bin']} | ΔMAE {sm['paired_difference']:+.1f}",xlim=(0,90),ylim=(0,y_max*1.05),xticks=(0,9,30,60,90))
        ax.grid(alpha=.22);ax.title.set_fontsize(10)
    fig.suptitle('Frozen community on 12 unseen Twitter15 events · two seeds per policy',fontsize=15)
    fig.supxlabel('Minutes',y=.072);fig.supylabel('Cumulative distinct participants',x=.014)
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.017),ncol=3,frameon=False)
    fig.tight_layout(rect=(.035,.09,1,.955));fig.savefig(root/'frozen-twitter15-curves.png',dpi=155)
    print(stats);print('Wins/total:',summary['improved'],len(ids))


def add_inputs(p):
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--frozen-policy',type=Path,required=True)
    p.add_argument('--shared-policy',type=Path,required=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('plan');a.add_argument('output',type=Path);a.add_argument('--archive',type=Path,required=True);add_inputs(a)
    a=sub.add_parser('run');a.add_argument('output',type=Path);a.add_argument('manifest',type=Path);add_inputs(a)
    a.add_argument('--ports',type=int,nargs=2,default=[18531,18532])
    a=sub.add_parser('analyze');a.add_argument('output',type=Path);a.add_argument('manifest',type=Path)
    a=p.parse_args()
    if a.command=='plan': plan(a)
    elif a.command=='run': run(a)
    else: analyze(a.output,a.manifest)
