"""Audit matched prompt-only trials, prepare filtered optimizer feedback and plot held-out results."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from local_vllm import write


def data(root, name):
    directory = root / name
    rows = json.loads((directory / 'runs.json').read_text(encoding='utf-8'))
    out = {}
    for row in rows:
        folder = directory / row['folder']
        cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        trace = json.loads((folder / 'diagnostics.json').read_text(encoding='utf-8'))
        assert len(trace) == 30 and sum(t['active'] for t in trace) == row['decisions']
        assert all(t['activated'] == t['active'] + t['missed'] for t in trace)
        row.update(config=cfg, trace=trace)
        out[(row['event'], row['seed'])] = row
    assert len(out) == len(rows)
    return out


def match(baseline, variant):
    assert baseline.keys() == variant.keys()
    for key in baseline:
        b, v = baseline[key], variant[key]
        assert b['config'] == {k:x for k,x in v['config'].items() if k!='personal_prompt_sha256'}
        assert v['config']['personal_prompt_sha256']
        assert [(r['active'],r['activated']) for r in b['trace']] == [(r['active'],r['activated']) for r in v['trace']]
        assert all(sum(role['exposed'] for role in r.get('roles',{}).values()) == r['active'] for r in v['trace'])


def evidence(folder):
    b, v = data(folder,'train-baseline'), data(folder,'train-v1')
    match(b,v)
    rows = []
    for i,key in enumerate(b,1):
        role_counts = defaultdict(Counter)
        for t in v[key]['trace']:
            for role, values in t.get('roles',{}).items():
                role_counts[role].update(values)
        rows.append(dict(anonymous_scenario=i, baseline_simulated_reference=b[key]['checkpoints'],
                         personalized_simulated_reference=v[key]['checkpoints'],
                         baseline_curve_mae=b[key]['curve_mae'], personalized_curve_mae=v[key]['curve_mae'],
                         simulated_role_actions={key:dict(value) for key,value in role_counts.items()}))
    write(folder / 'v1-evidence.json', rows)


def summary(rows):
    score=mean(r['curve_mae'] for r in rows.values())
    results=[]
    for (event,seed),row in rows.items():
        trace=row['trace']
        actions=Counter()
        for t in trace:
            actions.update(t['actions'])
        results.append(dict(event=event, seed=seed, checkpoints=row['checkpoints'], curve_mae=row['curve_mae'],
                            decisions=row['decisions'], actions=dict(actions), folder=row['folder']))
    return dict(curve_mae=score,
                checkpoint_mae=mean(abs(s-ref) for r in rows.values() for s,ref in r['checkpoints'].values()),
                runs=results)


def select(folder):
    baseline = data(folder,'train-baseline')
    contenders = {'v1':data(folder,'train-v1'),'v2':data(folder,'train-v2')}
    if (folder/'train-v3'/'runs.json').exists():
        contenders['v3'] = data(folder,'train-v3')
    for rows in contenders.values():
        match(baseline,rows)
    result = dict(baseline=summary(baseline), **{k:summary(v) for k,v in contenders.items()})
    winner=min(contenders, key=lambda name:result[name]['curve_mae'])
    write(folder/'selection.json',dict(winner=winner, train=result, criterion='mean three-minute cumulative MAE'))
    print('Selected:',winner,'train MAEs:',{k:round(v['curve_mae'],2) for k,v in result.items()})


def report(folder):
    base, variant = data(folder,'holdout-baseline'),data(folder,'holdout-personal')
    match(base,variant)
    hashes={row['config']['personal_prompt_sha256'] for row in variant.values()}
    selected = json.loads((folder/'selection.json').read_text(encoding='utf-8'))
    import hashlib
    assert hashes=={hashlib.sha256((folder/selected['winner']/'prompt-bank.json').read_bytes()).hexdigest()}
    result=dict(selected, holdout_baseline=summary(base),holdout_personal=summary(variant))
    write(folder/'comparison.json',result)
    plot(folder, base, variant)
    print('Held-out MAEs:',round(result['holdout_baseline']['curve_mae'],2),round(result['holdout_personal']['curve_mae'],2))


def plot(folder, baseline, variant):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.interpolate import PchipInterpolator

    names={'518870005677826050':'HP business split', '532275383430041600':'Big Bank Hank news'}
    events=list(dict.fromkeys(event for event,_ in baseline))
    fig,axes=plt.subplots(1,len(events),figsize=(10,4.25),sharey=True,layout='constrained')
    for ax,event in zip(axes,events):
        def read(scope,row):
            with (folder/scope/row['folder']/'curves.csv').open(encoding='utf-8',newline='') as f:
                return [r for r in csv.DictReader(f) if int(r['minute'])%3==0]
        refs=[]
        for scope,rows,color,label in (('holdout-baseline',baseline,'#a16125','Shared baseline'),
                                       ('holdout-personal',variant,'#007c85','Personalized')):
            series=[read(scope,row) for (e,_),row in rows.items() if e==event]
            x=[int(r['minute']) for r in series[0]]
            dense=np.linspace(0,90,361)
            y=np.array([[int(r['sim_scale']) for r in run] for run in series])
            yy=np.array([PchipInterpolator(x,row)(dense) for row in y])
            ax.plot(dense,yy.mean(axis=0),c=color,lw=2,label=label)
            ax.fill_between(dense,yy.min(axis=0),yy.max(axis=0),color=color,alpha=.12)
            refs=[int(r['real_scale']) for r in series[0]]
        ax.plot(dense,PchipInterpolator(x,refs)(dense),c='#263646',lw=2,label='Twitter15 reference')
        ax.set(xlabel='Minutes',title=names[event],xlim=(0,90),xticks=[0,9,30,60,90]); ax.grid(alpha=.2)
    axes[0].set_ylabel('Cumulative distinct participants')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    fig.suptitle('Personalized prompts at fixed exposure (mean and range across two seeds)')
    fig.savefig(folder/'personal-prompt-holdout.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('step',choices=['evidence','select','report'])
    args=p.parse_args()
    {'evidence':evidence,'select':select,'report':report}[args.step](args.output)
