import argparse
import csv
import hashlib
import json
import math
import pickle
import statistics
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

parser = argparse.ArgumentParser(description='Verify and compare a completed OASIS 2 x 2 batch')
parser.add_argument('batch', type=Path)
batch = parser.parse_args().batch.resolve()
root = batch.parent
conditions=[('baseline','baseline'),('baseline','active'),('early','baseline'),('early','active')]
metrics=['scale','depth','max_breadth']
horizons=[9,30,60,90]
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
runs=[]
common_config=None
reference = {}
for metric in metrics:
    folder = root.parent / 'upstream/data/twitter_dataset/real_world_prop_data'
    path = folder / f'real_data_{metric}/False_Business_0.pkl'
    reference[metric] = pickle.loads(path.read_bytes())[:91]
schedules={}
for activation,prompt in conditions:
    for rep in range(1,4):
        label=f'{activation}-{prompt}-{rep}'
        log=(batch/f'{label}.log').read_text(encoding='utf-8',errors='replace')
        run_id=log.splitlines()[0].rsplit('\\',1)[-1]
        p=root/run_id
        s=read(p/'summary.json')
        assert s['status']=='complete' and s['horizon_minutes']==90, label
        c=read(p/'config.json')
        assert c['temperature']==0.4 and c['seed']==42 and c['rounds']==30 and c['early_minutes']==30
        assert c['activation_probability']==0.10 and c['early_activation']==(0.30 if activation=='early' else None)
        assert c['prompt_policy']==prompt
        common={k:v for k,v in c.items() if k not in ('early_activation','prompt_policy')}
        if common_config is None:
            common_config=common
        assert common==common_config
        for path,digest in c['input_sha256'].items():
            assert hashlib.sha256((root.parent/'upstream'/path).read_bytes()).hexdigest()==digest
        actions=[json.loads(line) for line in (p/'actions.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(actions)==s['api_decisions'] and Counter(a['action'] for a in actions)==s['actions']
        schedule=[(a['round'],a['agent']) for a in actions]
        assert len(set(schedule))==len(schedule)
        assert schedules.setdefault(activation,schedule)==schedule
        exposures=Counter()
        people=set()
        early_people=set()
        early_repost=0
        for a in actions:
            number=a['request']
            prefix=p/'requests'/f"{number:06d}.attempt-{a['attempts']}"
            req=read(Path(str(prefix)+'.request.json'))
            res=read(Path(str(prefix)+'.response.json'))
            choice=res['choices'][0]
            assert req['body']['temperature']==0.4 and res['model']==c['model']
            assert choice['finish_reason']=='stop' and choice['message']['content'].strip()==a['selected_letter']
            prompt_data=json.loads(req['body']['messages'][-1]['content'])
            assert prompt_data['options'][a['selected_letter']]==[a['action'],a['target']]
            feed=prompt_data['feed']
            if feed:
                people.add(a['agent'])
                if a['round']<=10: early_people.add(a['agent'])
                exposures['feed_impressions']+=1
                exposures['root_impressions']+=any(v['post']==0 for v in feed)
                exposures['repost_impressions']+=any(v['post']!=0 for v in feed)
            if a['action']=='repost':
                assert a['target'] in {v['post'] for v in feed}
                early_repost+=a['round']<=10
        nodes=read(p/'cascade.json')
        assert len(nodes)==len({n['author'] for n in nodes})
        assert nodes[0]['author']==32 and nodes[0]['minute']==nodes[0]['depth']==0
        for n,a in zip(nodes[1:],(a for a in actions if a['action']=='repost'),strict=True):
            parent=nodes[n['parent']]
            assert (n['author'],n['parent'])==(a['agent'],a['target'])
            assert parent['minute']<n['minute']==a['round']*3 and n['depth']==parent['depth']+1
        with (p/'curves.csv').open() as f:
            rows=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
        assert [r['minute'] for r in rows]==list(range(91))
        curves={m:[r[f'sim_{m}'] for r in rows] for m in metrics}
        obs={m:[r[f'real_{m}'] for r in rows] for m in metrics}
        assert reference==obs
        for r in rows:
            levels=Counter(n['depth'] for n in nodes if n['minute']<=r['minute'])
            assert (r['sim_scale'],r['sim_depth'],r['sim_max_breadth'])==(
                sum(levels.values()),max(levels),max((v for k,v in levels.items() if k),default=0))
        for m in metrics:
            error=math.sqrt(statistics.mean((a-b)**2 for a,b in zip(curves[m],obs[m])))/max(obs[m])
            assert math.isclose(error,s['comparison'][m]['nrmse'])
        runs.append(dict(run_id=run_id,activation=activation,prompt=prompt,repeat=rep,decisions=len(actions),
                         early_decisions=sum(a['round']<=10 for a in actions),actions=s['actions'],curves=curves,
                         nrmse={m:s['comparison'][m]['nrmse'] for m in metrics},
                         exposures=dict(exposures,unique_agents=len(people),early_unique_agents=len(early_people)),
                         early_reposts=early_repost,attempts=sum(a['attempts'] for a in actions)))
assert set(schedules['baseline']).issubset(schedules['early'])
assert [s for s in schedules['baseline'] if s[0]>10]==[s for s in schedules['early'] if s[0]>10]
groups=[]
for activation,prompt in conditions:
    subset=[r for r in runs if (r['activation'],r['prompt'])==(activation,prompt)]
    mean=statistics.mean
    groups.append(dict(activation=activation,prompt=prompt,replicates=[r['run_id'] for r in subset],
                       decisions=subset[0]['decisions'],early_decisions=subset[0]['early_decisions'],
                       mean_early_unique_exposed=mean(r['exposures']['early_unique_agents'] for r in subset),
                       mean_reposts_per_decision=mean(r['actions'].get('repost',0)/r['decisions'] for r in subset),
                       mean_early_reposts=mean(r['early_reposts'] for r in subset),
                       mean_nrmse={m:mean(r['nrmse'][m] for r in subset) for m in metrics},
                       values={m:{h:[r['curves'][m][h] for r in subset] for h in horizons} for m in metrics}))
report=dict(status='verified',configuration=common_config,reference={m:{h:reference[m][h] for h in horizons} for m in metrics},
            groups=groups,runs=[{k:v for k,v in r.items() if k!='curves'} for r in runs])
(batch/'comparison.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
with (batch/'curves.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['minute','series','scale','depth','max_breadth'])
    for minute in range(91):
        w.writerow([minute,'real',*(reference[m][minute] for m in metrics)])
        for run in runs:
            w.writerow([minute,run['run_id'],*(run['curves'][m][minute] for m in metrics)])
fig, axs=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
minutes = np.arange(91)
dense_minutes = np.linspace(0, 90, 901)


def smooth(values):
    return PchipInterpolator(minutes, values)(dense_minutes)


for ax,m,title in zip(axs,metrics,['Cascade size','Maximum depth','Maximum breadth']):
    ax.plot(dense_minutes, smooth(reference[m]), label='Twitter15 reference',
            color='#1f2937', linewidth=2)
    for (activation,prompt),color in zip(conditions,['#007c83','#a34267','#b76d13','#5a4bb7']):
        curves=[r['curves'][m] for r in runs if (r['activation'],r['prompt'])==(activation,prompt)]
        interpolated = np.stack([smooth(curve) for curve in curves])
        ax.fill_between(dense_minutes, interpolated.min(axis=0), interpolated.max(axis=0),
                        color=color, alpha=.12)
        ax.plot(dense_minutes, interpolated.mean(axis=0), color=color,
                label=f'{activation} / {prompt}')
    ax.axvline(30,color='#a0a0a0',linestyle=':',linewidth=1)
    ax.set(title=title,xlabel='Minutes after source post',xlim=(0,90),ylim=(0,None))
    ax.grid(alpha=.2)
axs[0].legend(frameon=False,fontsize=8)
fig.suptitle('OASIS Twitter15: 2 x 2 factorial experiment, mean and range of 3 runs')
fig.savefig(batch/'curves-smooth.png',dpi=180)
print(json.dumps({k:v for k,v in report.items() if k not in ('configuration','runs')},indent=2))
