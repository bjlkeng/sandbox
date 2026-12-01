"""Declared small CartPole comparison: pilots, fixed jobs, and raw-only reports."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from cartpole.train import TrainConfig, train

METHODS={'full_return':('Full return','#4477aa'),'reward_to_go':('Reward-to-go','#228833'),
         'baseline':('MC baseline','#aa7733'),'td':('TD','#cc6677'),
         'n_step':('n=5','#66aabb'),'gae':('GAE .95','#aa4499')}


def pilots(output_dir):
    """One CPU pilot seed, two actor rates on baseline/GAE, one CUDA timing run.

    Final settings freeze BEFORE final jobs. CPU pilots use seed901, excluded
    from final seeds0..4. The limited rate selection averages baseline/GAE final
    evaluation means; ties choose the lower rate. This is a pilot heuristic,
    not evidence of an optimal rate. CUDA is retained for the requested GPU
    experiment; timings include real control/learner work, not a hardware benchmark.
    """
    root=Path(output_dir);root.mkdir(parents=True,exist_ok=False)
    records=[]
    cases=[(m,.003,'cpu') for m in METHODS]+[(m,.001,'cpu') for m in ('baseline','gae')]+[('gae',.003,'cuda')]
    for mode,rate,device in cases:
        name=f'{mode}-{rate:g}-{device}'
        cfg=TrainConfig(mode=mode,seed=901,budget=3000,device=device,actor_lr=rate,eval_interval=1500,eval_episodes=3)
        raw=train(cfg,root/name)
        records.append({'name':name,'mode':mode,'actor_lr':rate,'device':device,
                        'final_mean':raw['evaluations'][-1]['mean_return'],
                        'actor_updates':raw['actor_updates'],'runtime_seconds':raw['runtime_seconds']})
    scores={rate:float(np.mean([r['final_mean'] for r in records if r['device']=='cpu'
            and r['mode'] in ('baseline','gae') and r['actor_lr']==rate])) for rate in (.001,.003)}
    selected=max(scores,key=lambda rate:(scores[rate],-rate))
    common=asdict(TrainConfig(budget=100000,device='cuda',actor_lr=selected,eval_interval=10000,eval_episodes=5))
    protocol={'schema_version':1,'methods':list(METHODS),'seeds':[0,1,2,3,4],'common_config':common,
              'pilot_records':records,'rate_selection_scores':scores,'selected_actor_lr':selected,
              'selection_rule':'CPU pilot seed901 baseline/GAE mean final return; tie lower rate; no post-comparison retuning',
              'device_choice':'CUDA requested; CPU reference/timing pilots retained; not a speed-optimality claim',
              'scope':'100000 training interactions per run; evaluation additional; five seeds; same actor capacity',
              'normalization':False,'entropy_coefficient':0.,'workers':3}
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2,allow_nan=False)+'\n')
    print('FROZEN actor rate',selected,'final seeds0..4,100000 interactions each; protocol',root/'protocol.json',flush=True)
    return protocol


def run_protocol(protocol_path,output_dir,workers=3):
    protocol=json.loads(Path(protocol_path).read_text())
    if type(workers) is not int or not 1<=workers<=3:raise ValueError('use1..3 jobs to bound GPU resource use')
    root=Path(output_dir);root.mkdir(parents=True,exist_ok=False)
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (root/'configs').mkdir();(root/'logs').mkdir()
    jobs=[]
    for mode in protocol['methods']:
        for seed in protocol['seeds']:
            cfg=TrainConfig(**(protocol['common_config']|{'mode':mode,'seed':seed}));cfg.validate()
            relative=f'{mode}/seed{seed}'
            config=root/'configs'/f'{mode}-seed{seed}.json'
            config.write_text(json.dumps(asdict(cfg),indent=2)+'\n')
            jobs.append((mode,seed,relative,config))
    def job(item):
        mode,seed,relative,config=item
        with (root/'logs'/f'{mode}-seed{seed}.log').open('w') as log:
            subprocess.run([sys.executable,'-m','cartpole.train','run','--config',str(config),
                            '--output-dir',str(root/relative)],check=True,stdout=log,stderr=subprocess.STDOUT,
                           env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        raw=json.loads((root/relative/'metrics.json').read_text())
        result={'mode':mode,'seed':seed,'path':relative,'final_mean':raw['evaluations'][-1]['mean_return']}
        print('FINISHED',mode,seed,'final',result['final_mean'],flush=True)
        return result
    started=perf_counter();results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(job,item) for item in jobs]):
            results.append(future.result())
            (root/'index.json').write_text(json.dumps({'runs':results,'workers':workers,'wall_seconds':perf_counter()-started},indent=2)+'\n')
    print('ALL JOBS COMPLETE',len(results),'wall seconds',perf_counter()-started,flush=True)


def summarize(root):
    """Read only raw metrics/configuration; never train, evaluate or load a GPU."""
    root=Path(root);protocol=json.loads((root/'protocol.json').read_text())
    index=json.loads((root/'index.json').read_text())
    if len(index['runs'])!=len(protocol['methods'])*len(protocol['seeds']):raise ValueError('comparison is incomplete')
    result={'schema_version':1,'protocol':protocol,'execution':index,'methods':{}}
    for mode in protocol['methods']:
        runs=[json.loads((root/mode/f'seed{seed}'/'metrics.json').read_text()) for seed in protocol['seeds']]
        for seed,raw in zip(protocol['seeds'],runs):
            expected=protocol['common_config']|{'mode':mode,'seed':seed}
            if raw['config']!=expected or raw['train_interactions']!=expected['budget']:
                raise ValueError('run differs from the frozen protocol/budget')
        times=[e['train_interactions'] for e in runs[0]['evaluations']]
        if any([e['train_interactions'] for e in r['evaluations']]!=times for r in runs):raise ValueError('evaluation grids differ')
        values=np.array([[e['mean_return'] for e in r['evaluations']] for r in runs])
        variability=[]
        for lo,hi in zip(times,times[1:]):
            norms=[u['gradient_norm'] for r in runs for u in r['updates'] if lo<u['train_interactions']<=hi]
            variability.append({'interactions':hi,'count':len(norms),'q25':float(np.quantile(norms,.25)) if norms else None,
                                'median':float(np.median(norms)) if norms else None,'q75':float(np.quantile(norms,.75)) if norms else None,
                                'zero_fraction':float(np.mean(np.asarray(norms)==0)) if norms else None})
        result['methods'][mode]={'times':times,'seed_returns':values.tolist(),'mean':values.mean(0).tolist(),
                                'seed_standard_deviation':values.std(0,ddof=1).tolist(),
                                'gradient_norms':variability,
                                'runs':[{'seed':r['config']['seed'],'actor_updates':r['actor_updates'],
                                         'critic_updates':r['critic_updates'],'evaluation_interactions':r['evaluation_interactions'],
                                         'unupdated_transitions':r['unupdated_transitions'],
                                         'gradient_clip_fraction':float(np.mean([u['gradient_norm']>r['config']['max_grad_norm'] for u in r['updates']])) if r['updates'] else None,
                                         'zero_gradient_norm_fraction':float(np.mean([u['gradient_norm']==0 for u in r['updates']])) if r['updates'] else None,
                                         'maximum_original_episode_time':max((u.get('end_t',0) for u in r['updates']),default=0) if mode in ('td','n_step','gae') else None,
                                         'runtime_seconds':r['runtime_seconds']} for r in runs]}
    result['versions']=runs[0]['versions']
    result['architecture']=runs[0]['architecture']
    result['interpretation']={
        'returns':'stochastic capped500 evaluation mean per seed; ribbon=one sample SD across5 seeds, not CI',
        'gradients':'preclip actor gradient-norm median/IQR across updates and seeds in each interaction bin',
        'gradient_plot_floor':1e-12,
        'gradient_limit':'changing-policy magnitude variability, NOT frozen-policy vector variance or bias; update normalizations/frequencies differ',
        'numerics':'outer gamma**original_episode_time decays within long uncapped episodes; float32 weights/norms can underflow. Recorded norm zero need not mean an exact mathematical zero gradient.',
        'ceiling':'CartPole500 cap can hide differences; no requirement that all methods solve',
        'budget':'exact equal training interactions; evaluation counted separately; incomplete MC batches preserved and not updated',
        'scope':'one modest predeclared protocol; no post-hoc retuning, universal ordering or significance claim'}
    return result


def figures(summary):
    import matplotlib.pyplot as plt
    learning,ax=plt.subplots(figsize=(9,5),layout='constrained')
    gradients,gax=plt.subplots(figsize=(9,5),layout='constrained')
    gradients.get_layout_engine().set(rect=(0,.035,1,.965))
    seeds,saxes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True,layout='constrained')
    for panel,(mode,data) in enumerate(summary['methods'].items()):
        label,color=METHODS[mode];x=np.asarray(data['times']);mean=np.asarray(data['mean']);sd=np.asarray(data['seed_standard_deviation'])
        ax.plot(x,mean,color=color,label=label);ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.1)
        norms=data['gradient_norms'];gx=[d['interactions'] for d in norms]
        # All raw values stay in JSON; zeros/tiny positives share a display floor.
        floor=lambda value: np.nan if value is None else max(1e-12,value)
        gax.plot(gx,[floor(d['median']) for d in norms],color=color,label=label)
        gax.fill_between(gx,[floor(d['q25']) for d in norms],[floor(d['q75']) for d in norms],color=color,alpha=.1)
        sa=saxes.flat[panel]
        for seed,row in zip(summary['protocol']['seeds'],data['seed_returns']):sa.plot(x,row,alpha=.5,label=f'seed{seed}')
        sa.plot(x,mean,color='black',linewidth=2,label='Mean');sa.set_title(label);sa.set_ylim(0,510)
    ax.axhline(500,color='.5',linestyle=':',label='Evaluation cap 500')
    ax.set(xlabel='Training interactions (evaluation extra)',ylabel='Capped evaluation return',title='CartPole: fixed architecture and 100,000 interactions per seed\nFive seeds; mean ± one seed SD, not a confidence interval')
    ax.legend(ncol=2,fontsize=9);ax.grid(alpha=.15)
    gax.set(xlabel='Training interactions',ylabel='Pre-clipping actor gradient L2 norm (log)',
            title='Gradient-magnitude variability while policies change\nMedian/IQR of update norms; not frozen-policy vector variance')
    gax.set_yscale('log');gax.legend(ncol=2,fontsize=9);gax.grid(alpha=.15)
    gradients.text(.5,.005,'Norms < 1e-12 displayed at floor; raw values retained. Episode/segment sums and update counts differ.',ha='center',fontsize=8)
    for sa in saxes.flat:sa.grid(alpha=.15);sa.set_xlabel('Training interactions');sa.set_ylabel('Capped return')
    seeds.suptitle('Individual seed trajectories; black = mean (cap 500)',fontsize=13)
    seeds.legend(*saxes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=6,fontsize=9)
    return {'learning.png':learning,'gradient_norms.png':gradients,'seeds.png':seeds}


def write_report(summary,output_dir):
    import matplotlib.pyplot as plt
    path=Path(output_dir);path.mkdir(parents=True,exist_ok=False)
    (path/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    plots=figures(summary)
    try:
        for name,fig in plots.items():fig.savefig(path/name,dpi=150,facecolor='white')
    finally:
        for fig in plots.values():plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    pilot=commands.add_parser('pilot');pilot.add_argument('--output-dir',type=Path,required=True)
    run=commands.add_parser('run');run.add_argument('--protocol',type=Path,required=True);run.add_argument('--output-dir',type=Path,required=True);run.add_argument('--workers',type=int,default=3)
    report=commands.add_parser('report');report.add_argument('path',type=Path);report.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.command=='pilot':pilots(args.output_dir)
    elif args.command=='run':run_protocol(args.protocol,args.output_dir,args.workers)
    else:
        import matplotlib
        matplotlib.use('Agg');write_report(summarize(args.path),args.output_dir)
        print('Rebuilt report from raw metrics without training/evaluation/GPU computation.')

if __name__=='__main__':main()
