"""A bounded seven-method checkpoint demonstration, not a new benchmark claim."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np
from cartpole.comparison import METHODS as BASE_METHODS
from cartpole.train import TrainConfig
from cartpole.ppo_train import PPOConfig

METHODS=BASE_METHODS|{'td':('TD(0)','#cc6677'),'ppo':('PPO-Clip','#ee8833')}


def freeze_protocol(pilot_summary,output):
    """Freeze before jobs. Three seeds/30k steps are a visualization demonstration."""
    pilots=json.loads(Path(pilot_summary).read_text())['pilots']
    chosen=max(pilots,key=lambda p:(p['evaluations'][-1]['mean_return'],-p['config']['actor_lr']))
    common=dict(budget=30000,device='cuda',eval_interval=5000,eval_episodes=5)
    protocol=dict(schema_version=1,methods=list(METHODS),seeds=[0,1,2],checkpoints=list(range(0,30001,5000)),
        configs={mode:asdict(TrainConfig(mode=mode,**common)) for mode in BASE_METHODS},
        ppo_config=asdict(PPOConfig(actor_lr=chosen['config']['actor_lr'],**common)),
        pilot_summary=json.loads(Path(pilot_summary).read_text()),workers=3,
        selection='First two evaluation episodes for every seed, method and saved stage; no best-case selection',
        scope='Short 30k-interaction/3-seed learning-stage demonstration; distinct from prior 100k/5-seed experiment',
        objective='Preserve original discounted-start-state time weights; uncapped training / capped500 evaluation',
        limits='Different packet sizes, actor/critic update counts, learning rates and clipping; no isolated optimizer or universal ranking claim')
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as handle:json.dump(protocol,handle,indent=2,allow_nan=False);handle.write('\n')
    return protocol


def run(protocol_path,output_dir):
    protocol=json.loads(Path(protocol_path).read_text());root=Path(output_dir);root.mkdir(parents=True,exist_ok=False)
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (root/'configs').mkdir();(root/'logs').mkdir()
    jobs=[]
    for mode in protocol['methods']:
        for seed in protocol['seeds']:
            cfg=(protocol['ppo_config'] if mode=='ppo' else protocol['configs'][mode])|{'seed':seed}
            path=root/'configs'/f'{mode}-seed{seed}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
            jobs.append((mode,seed,path))
    def job(item):
        mode,seed,config=item
        module='cartpole.ppo_train' if mode=='ppo' else 'cartpole.train'
        arguments=[sys.executable,'-m',module,'run','--config',str(config),'--output-dir',str(root/mode/f'seed{seed}')]
        if mode!='ppo':arguments+=['--save-evaluation-checkpoints']
        with (root/'logs'/f'{mode}-seed{seed}.log').open('w') as log:
            subprocess.run(arguments,check=True,stdout=log,stderr=subprocess.STDOUT,
                           env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        raw=json.loads((root/mode/f'seed{seed}/metrics.json').read_text())
        if [c['train_interactions'] for c in raw['checkpoints']]!=protocol['checkpoints']:raise ValueError('missing checkpoint')
        result=dict(mode=mode,seed=seed,final_mean=raw['evaluations'][-1]['mean_return'])
        print('FINISHED',mode,seed,result['final_mean'],flush=True);return result
    began=perf_counter();completed=[]
    with ThreadPoolExecutor(max_workers=protocol['workers']) as pool:
        for future in as_completed([pool.submit(job,item) for item in jobs]):
            completed.append(future.result())
            (root/'index.json').write_text(json.dumps(dict(runs=completed,wall_seconds=perf_counter()-began),indent=2)+'\n')
    print('COMPLETE',len(completed),'jobs',perf_counter()-began,'seconds',flush=True)


def summarize(root):
    root=Path(root);p=json.loads((root/'protocol.json').read_text());index=json.loads((root/'index.json').read_text())
    if len(index['runs'])!=len(p['methods'])*len(p['seeds']):raise ValueError('demonstration incomplete')
    summary=dict(protocol=p,execution=index,methods={})
    for mode in p['methods']:
        runs=[json.loads((root/mode/f'seed{seed}/metrics.json').read_text()) for seed in p['seeds']]
        for seed,r in zip(p['seeds'],runs):
            cfg=(p['ppo_config'] if mode=='ppo' else p['configs'][mode])|{'seed':seed}
            if r['config']!=cfg or r['train_interactions']!=cfg['budget']:raise ValueError('protocol mismatch')
            if [e['train_interactions'] for e in r['evaluations']]!=p['checkpoints']:raise ValueError('evaluation mismatch')
        returns=np.array([[e['mean_return'] for e in r['evaluations']] for r in runs])
        summary['methods'][mode]=dict(times=p['checkpoints'],seed_returns=returns.tolist(),mean=returns.mean(0).tolist(),
            seed_standard_deviation=returns.std(0,ddof=1).tolist(),
            runs=[dict(seed=r['config']['seed'],actor_updates=r['actor_updates'],critic_updates=r['critic_updates'],
                       cycles=len(r['updates']),evaluation_interactions=r['evaluation_interactions'],
                       unupdated_transitions=r['unupdated_transitions'],runtime_seconds=r['runtime_seconds']) for r in runs])
    summary['versions']=runs[0]['versions'];return summary


def report(root,output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=summarize(root);out=Path(output_dir);out.mkdir(parents=True,exist_ok=False)
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    seeds,axes=plt.subplots(4,2,figsize=(11,12),sharex=True,sharey=True,layout='constrained')
    for a,(mode,d) in zip(axes.flat,s['methods'].items()):
        label,color=METHODS[mode];x=np.asarray(d['times']);y=np.asarray(d['mean']);sd=np.asarray(d['seed_standard_deviation'])
        ax.plot(x,y,label=label,color=color);ax.fill_between(x,y-sd,y+sd,color=color,alpha=.1)
        for seed,row in zip(s['protocol']['seeds'],d['seed_returns']):a.plot(x,row,label=f'seed{seed}',alpha=.6)
        a.plot(x,y,color='black',linewidth=2,label='Mean');a.set_title(label);a.grid(alpha=.15);a.set_ylim(0,510)
        a.set_xlabel('Training interactions');a.set_ylabel('Capped return')
    axes.flat[-1].set_axis_off();seeds.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=4)
    seeds.suptitle('Short learning-stage demonstration: every seed; black = mean')
    ax.axhline(500,color='.5',linestyle=':',label='Evaluation cap500');ax.grid(alpha=.15)
    ax.set(xlabel='Training interactions (evaluation additional)',ylabel='Capped stochastic evaluation return',
           title='Seven methods, 30,000 interactions per seed; three seeds\nMean ± one seed SD, not a confidence interval or definitive ranking')
    ax.legend(ncol=3,fontsize=9)
    ax.set_xlim(0,s['protocol']['checkpoints'][-1])
    fig.savefig(out/'learning.png',dpi=150,facecolor='white');seeds.savefig(out/'seeds.png',dpi=150,facecolor='white')
    bounds=ax.get_position()
    s['chart_bounds']=dict(x0=bounds.x0,x1=bounds.x1,y0=bounds.y0,y1=bounds.y1)
    plt.close(fig);plt.close(seeds)
    diagnostic,da=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for seed in s['protocol']['seeds']:
        raw=json.loads((Path(root)/'ppo'/f'seed{seed}'/'metrics.json').read_text())
        x=[u['train_interactions'] for u in raw['updates']]
        for a,key,title in zip(da.flat,('approx_kl','clip_fraction','entropy','actor_updates'),
            ('Approximate KL(old || new)','Ratios outside clip interval (fraction)','Policy entropy (nats)','Actor optimizer steps per fresh packet')):
            a.plot(x,[u[key] for u in raw['updates']],label=f'seed{seed}')
            a.set(xlabel='Training interactions',ylabel=title);a.grid(alpha=.15)
    da[0,0].axhline(s['protocol']['ppo_config']['target_kl'],color='.5',linestyle=':',linewidth=1)
    da[0,0].legend(fontsize=8)
    diagnostic.suptitle('PPO diagnostics on fresh packets: every training seed')
    diagnostic.savefig(out/'ppo_training_diagnostics.png',dpi=150,facecolor='white');plt.close(diagnostic)
    (out/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    return s


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    f=sub.add_parser('freeze');f.add_argument('pilot_summary',type=Path);f.add_argument('--output',type=Path,required=True)
    r=sub.add_parser('run');r.add_argument('protocol',type=Path);r.add_argument('--output-dir',type=Path,required=True)
    p=sub.add_parser('report');p.add_argument('root',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    a=parser.parse_args()
    if a.command=='freeze':freeze_protocol(a.pilot_summary,a.output)
    elif a.command=='run':run(a.protocol,a.output_dir)
    else:report(a.root,a.output_dir)

if __name__=='__main__':main()
