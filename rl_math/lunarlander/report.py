"""Rebuild figures and descriptive summaries from raw JSON; no model loading."""
import argparse
import json
from pathlib import Path
import numpy as np

METHODS={'baseline':('REINFORCE + baseline','#4477aa'),
         'gae':('GAE actor-critic','#228833'),'ppo':('PPO-Clip','#ee7733')}
OUTCOMES=('landed','crash','out_of_bounds','timeout','other_termination')


def summarize(root):
    root=Path(root)
    p=json.loads((root/'protocol.json').read_text())
    execution=json.loads((root/'index.json').read_text())
    expected={(m,s) for m in p['methods'] for s in p['seeds']}
    if len(execution['runs'])!=len(expected) or {(r['mode'],r['seed']) for r in execution['runs'] if r['status']=='complete'}!=expected:
        raise ValueError('show failed/incomplete runs; do not silently drop seeds')
    summary=dict(protocol=p,execution=execution,methods={})
    for mode in p['methods']:
        runs=[]
        for seed in p['seeds']:
            r=json.loads((root/mode/f'seed{seed}'/'metrics.json').read_text())
            if r['config']!=p['configs'][mode]|{'seed':seed} or r['status']!='complete' or r['train_interactions']!=r['config']['budget']:
                raise ValueError('run differs from frozen protocol')
            if [e['train_interactions'] for e in r['evaluations']]!=p['stages']:
                raise ValueError('evaluation stages mismatch')
            for e in r['evaluations']:
                if len(e['returns'])!=r['config']['eval_episodes'] or len(e['outcomes'])!=len(e['returns']):
                    raise ValueError('evaluation sample count mismatch')
                for k in OUTCOMES:
                    if e['rates'][k]!=e['outcomes'].count(k)/len(e['outcomes']):
                        raise ValueError('outcome rate mismatch')
                if not np.isclose(e['mean_return'],np.mean(e['returns']),rtol=0,atol=1e-10):
                    raise ValueError('return mean mismatch')
            runs.append(r)
        y=np.array([[e['mean_return'] for e in r['evaluations']] for r in runs])
        curves={k:np.array([[e['rates'][k] for e in r['evaluations']] for r in runs]) for k in OUTCOMES}
        curves['length']=np.array([[np.mean(e['lengths']) for e in r['evaluations']] for r in runs])
        curves['elapsed_seconds']=np.array([[e['elapsed_seconds'] for e in r['evaluations']] for r in runs])
        summary['methods'][mode]=dict(stages=p['stages'],seed_returns=y.tolist(),mean=y.mean(0).tolist(),
            seed_standard_deviation=y.std(0,ddof=1).tolist(),
            curves={k:dict(seed_values=v.tolist(),mean=v.mean(0).tolist(),seed_standard_deviation=v.std(0,ddof=1).tolist())
                    for k,v in curves.items()},
            runs=[dict(seed=r['config']['seed'],train_interactions=r['train_interactions'],
                evaluation_interactions=r['evaluation_interactions'],actor_updates=r['actor_updates'],
                critic_updates=r['critic_updates'],cycles=len(r['updates']),unupdated_transitions=r['unupdated_transitions'],
                runtime_seconds=r['runtime_seconds'],final_returns=r['evaluations'][-1]['returns'],
                final_outcomes=r['evaluations'][-1]['outcomes']) for r in runs])
    summary['totals']={k:sum(r[k] for d in summary['methods'].values() for r in d['runs'])
                       for k in ('train_interactions','evaluation_interactions','actor_updates','critic_updates','unupdated_transitions')}
    summary['versions']=runs[0]['versions']
    if (root/'recovery-summary.json').exists():
        summary['recovery']=json.loads((root/'recovery-summary.json').read_text())
    return summary


def report(root, output_dir, *, annotate_settings=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from lunarlander.settings import annotate,table
    s=summarize(root)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=False)
    fig,ax=plt.subplots(figsize=(10,5.4),layout='constrained')
    individual,axes=plt.subplots(1,3,figsize=(13,4.1),sharex=True,sharey=True,layout='constrained')
    for a,(mode,d) in zip(axes,s['methods'].items()):
        label,color=METHODS[mode];x=np.array(d['stages']);y=np.array(d['mean']);sd=np.array(d['seed_standard_deviation'])
        ax.plot(x,y,color=color,label=label,lw=2);ax.fill_between(x,y-sd,y+sd,color=color,alpha=.13)
        for seed,row in zip(s['protocol']['seeds'],d['seed_returns']):
            a.plot(x,row,alpha=.65,label=f'Seed {seed}')
        a.plot(x,y,color='black',lw=2,label='Mean');a.set_title(label)
        a.set_xlabel('Training interactions');a.grid(alpha=.18);a.ticklabel_format(axis='x',style='sci',scilimits=(0,0))
    axes[0].set_ylabel('Evaluation return')
    individual.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=6)
    individual.suptitle(f'All {len(s["protocol"]["seeds"])} training seeds; black = mean. Five fixed evaluations per point.')
    ax.axhline(200,color='.55',linestyle=':',label='200 return reference')
    ax.set(xlabel='Training interactions (evaluation additional)',ylabel='Stochastic evaluation return (1,000-step horizon)',
           title=f'LunarLander: fixed architecture and 1,024,000 interactions per seed\n{len(s["protocol"]["seeds"])} seeds; mean ± one seed SD, not a confidence interval')
    ax.set_xlim(0,s['protocol']['stages'][-1]);ax.grid(alpha=.18);ax.legend(loc='best',fontsize=9)
    if annotate_settings:
        ax.set_title(f'LunarLander: revised joint setup; {s["protocol"]["stages"][-1]:,} interactions/seed\n{len(s["protocol"]["seeds"])} seeds; mean ± one seed SD, not a confidence interval')
        individual.suptitle('Revised setup: all five training seeds; black = mean; five stochastic evaluations per point')
        annotate(fig,s['protocol']);annotate(individual,s['protocol'])
        # The original outside-figure legend would overlap the new setup footer.
        for legend in list(individual.legends):legend.remove()
        individual.legend(*axes[0].get_legend_handles_labels(),loc='lower center',
                          bbox_to_anchor=(.5,1.02/individual.get_size_inches()[1]),ncol=6,fontsize=9)
    fig.savefig(out/'learning.png',dpi=160,facecolor='white')
    individual.savefig(out/'seeds.png',dpi=160,facecolor='white')
    bounds=ax.get_position();s['chart_bounds']=dict(x0=bounds.x0,x1=bounds.x1,y0=bounds.y0,y1=bounds.y1)
    plt.close(fig);plt.close(individual)
    outcome,oa=plt.subplots(2,3,figsize=(12,6.8),layout='constrained')
    for mode,d in s['methods'].items():
        label,color=METHODS[mode];x=np.array(d['stages'])
        for a,key,title in zip(oa.flat,('landed','crash','out_of_bounds','timeout','length','elapsed_seconds'),
            ('Settled non-crashing landing rate','Body-collision rate','Out-of-bounds rate','External timeout rate',
             'Mean evaluation episode length','Elapsed seconds per completed run')):
            curve=d['curves'][key];y=np.array(curve['mean']);sd=np.array(curve['seed_standard_deviation'])
            a.plot(x,y,label=label,color=color);a.fill_between(x,y-sd,y+sd,color=color,alpha=.1)
            a.set(xlabel='Training interactions',ylabel=title);a.grid(alpha=.18)
            if key in OUTCOMES:a.set_ylim(-.03,1.03)
    oa[0,0].legend(fontsize=8)
    outcome.suptitle('Physical outcomes, length and completed-run time; mean ± one training-seed SD\nLandings include off-pad rest; retry costs are separate; no isolated speed benchmark')
    if annotate_settings:annotate(outcome,s['protocol'])
    outcome.savefig(out/'outcomes.png',dpi=150,facecolor='white');plt.close(outcome)
    diagnostic,da=plt.subplots(2,2,figsize=(11,6.8),layout='constrained')
    for seed in s['protocol']['seeds']:
        raw=json.loads((Path(root)/'ppo'/f'seed{seed}'/'metrics.json').read_text())
        x=[u['train_interactions'] for u in raw['updates']]
        for a,key,title in zip(da.flat,('approx_kl','clip_fraction','entropy','actor_updates'),
            ('Sample approximate KL(old || new)','Ratios outside clip band (fraction)','Policy entropy (nats)',
             'Actor optimizer steps per fresh packet')):
            a.plot(x,[u[key] for u in raw['updates']],label=f'Seed {seed}',alpha=.65,lw=1)
            a.set(xlabel='Training interactions',ylabel=title);a.grid(alpha=.18)
    da[0,0].axhline(s['protocol']['configs']['ppo']['target_kl'],color='.4',ls=':',label='KL stopping threshold')
    da[0,0].legend(fontsize=8)
    diagnostic.suptitle('PPO diagnostics: all seeds, no smoothing\nOne step can overshoot KL; outside-band ratios need not be zero-gradient terms')
    if annotate_settings:annotate(diagnostic,s['protocol'])
    diagnostic.savefig(out/'ppo_diagnostics.png',dpi=150,facecolor='white');plt.close(diagnostic)
    work,wa=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for offset,(mode,d) in enumerate(s['methods'].items()):
        label,color=METHODS[mode]
        for a,key,title in zip(wa,('actor_updates','critic_updates','unupdated_transitions'),
                               ('Actor optimizer steps','Critic optimizer steps','Collected transitions left unfitted')):
            x=np.arange(len(d['runs']))+(offset-1)*.25
            y=[r[key] for r in d['runs']]
            if key=='unupdated_transitions':a.bar(x,y,width=.24,color=color,label=label)
            else:
                a.scatter(x,y,color=color,label=label)
                a.set_yscale('log');title+=' (log scale)'
            a.set(xlabel='Training seed',ylabel=title);a.set_xticks(np.arange(len(s['protocol']['seeds'])),s['protocol']['seeds'])
            a.grid(axis='y',alpha=.18)
    wa[0].legend(fontsize=8);work.suptitle('Optimizer work and unfitted data by training seed')
    if annotate_settings:annotate(work,s['protocol'])
    work.savefig(out/'work.png',dpi=150,facecolor='white');plt.close(work)
    if annotate_settings:table(s['protocol'],out/'settings.png')
    (out/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    return s


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();s=report(args.root,args.output_dir)
    print('Rebuilt from raw metrics without models, training, evaluation or GPU:',s['totals'])


if __name__=='__main__':main()
