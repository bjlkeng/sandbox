"""Replot retained PPO smoke diagnostics without collection or optimization."""
import argparse
import json
from pathlib import Path
import numpy as np


def report(paths,output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained');records=[]
    for path,color in zip(paths,('#4477aa','#aa4499','#228833')):
        raw=json.loads((Path(path)/'metrics.json').read_text());cfg=raw['config'];updates=raw['updates']
        label=f"actor lr {cfg['actor_lr']:g}";x=[u['train_interactions'] for u in updates]
        axes[0,0].plot([e['train_interactions'] for e in raw['evaluations']],[e['mean_return'] for e in raw['evaluations']],label=label,color=color)
        axes[0,1].plot(x,[u['approx_kl'] for u in updates],label=label+' sampled KL',color=color)
        axes[0,1].plot(x,[u['exact_kl'] for u in updates],linestyle='--',color=color,label=label+' exact KL')
        axes[1,0].plot(x,[u['clip_fraction']*100 for u in updates],color=color)
        axes[1,1].plot(x,[u['entropy'] for u in updates],color=color)
        records.append(dict(config=cfg,evaluations=raw['evaluations'],versions=raw['versions'],actor_updates=raw['actor_updates'],
            cycles=len(updates),early_stopped_cycles=sum(u['early_stopped'] for u in updates),runtime_seconds=raw['runtime_seconds'],
            maximum_approx_kl=max(u['approx_kl'] for u in updates),maximum_exact_kl=max(u['exact_kl'] for u in updates)))
    axes[0,0].set(ylabel='Capped evaluation return',title='Seed 901 pilots; not a multi-seed ranking',ylim=(0,510))
    axes[0,0].axhline(500,color='.6',linestyle=':',linewidth=1);axes[0,0].legend(fontsize=8)
    axes[0,1].set(ylabel='KL(old || new)',title='One optimizer step can overshoot the stop threshold')
    axes[0,1].axhline(.03,color='.6',linestyle=':',linewidth=1);axes[0,1].legend(fontsize=7)
    axes[1,0].set(ylabel='Ratios outside clip interval (%)',title='Outside interval is not always an inactive surrogate')
    axes[1,1].set(ylabel='Policy entropy (nats)',title='Stochastic exploration; no entropy bonus')
    for ax in axes.flat:ax.set_xlabel('Training interactions');ax.grid(alpha=.15)
    fig.savefig(output/'pilot_diagnostics.png',dpi=150,facecolor='white');plt.close(fig)
    (output/'pilot_summary.json').write_text(json.dumps(dict(pilots=records,selection='larger final pilot mean; tie lower actor rate; freeze before final demonstration'),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('paths',type=Path,nargs='+');parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();report(args.paths,args.output_dir)
