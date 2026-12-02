"""Labeled joint-setup results and paired original/revised curves from raw JSON."""
import argparse
import json
from pathlib import Path
import numpy as np
from lunarlander.report import report,METHODS
from lunarlander.settings import annotate,setup_rows,actor_rate_label


def paired(original, revised, output):
    import matplotlib.pyplot as plt
    old=json.loads((Path(original)/'summary.json').read_text())
    new=json.loads((Path(revised)/'summary.json').read_text())
    if old['protocol']['seeds']!=new['protocol']['seeds'] or old['protocol']['stages']!=new['protocol']['stages']:
        raise ValueError('paired curves require identical seed labels and stages')
    fig,axes=plt.subplots(1,3,figsize=(14,5.3),sharex=True,sharey=True,layout='constrained')
    comparisons={}
    for ax,mode in zip(axes,new['protocol']['methods']):
        label,color=METHODS[mode]
        for source,style,col,lab in ((old,'--','#657586','Original'),(new,'-',color,'Revised')):
            d=source['methods'][mode];x=np.array(d['stages']);y=np.array(d['mean']);sd=np.array(d['seed_standard_deviation'])
            ax.plot(x,y,ls=style,color=col,label=lab,lw=2);ax.fill_between(x,y-sd,y+sd,color=col,alpha=.1)
        ax.set(title=label,xlabel='Training interactions');ax.grid(alpha=.15);ax.legend()
        a,b=old['methods'][mode],new['methods'][mode]
        comparisons[mode]=dict(original_final_mean=a['mean'][-1],revised_final_mean=b['mean'][-1],
            original_final_seed_sd=a['seed_standard_deviation'][-1],revised_final_seed_sd=b['seed_standard_deviation'][-1],
            paired_seed_final_differences=(np.array(b['seed_returns'])[:,-1]-np.array(a['seed_returns'])[:,-1]).tolist(),
            original_landing_rate=a['curves']['landed']['mean'][-1],revised_landing_rate=b['curves']['landed']['mean'][-1])
    axes[0].set_ylabel('Stochastic evaluation return')
    fig.suptitle('Original versus revised setup: same five seed labels, budgets and evaluation settings\nMean ± sample seed SD; bundled changes do not isolate any one cause')
    annotate(fig,new['protocol'])
    # Keep the original settings on this diagram as well as the revised footer.
    fig.text(.012,.16,'Original: gamma=.99; lambda=.95; MC16 episodes; GAE/PPO16x128; actor.001 constant; PPOmini256, entropy0; other controls unchanged.',fontsize=8.3)
    fig.savefig(Path(output)/'before_after.png',dpi=150,facecolor='white');plt.close(fig)
    keys,oldrows=setup_rows(old['protocol']);_,newrows=setup_rows(new['protocol'])
    setup=dict(original=old['protocol']['configs'],revised=new['protocol']['configs'],
               rows=[dict(setting=a[0],original=a[1],revised=b[1]) for a,b in zip(oldrows,newrows)])
    (Path(output)/'setup-comparison.json').write_text(json.dumps(setup,indent=2)+'\n')
    (Path(output)/'before-after.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    return comparisons


def build(root,original_report,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=report(root,output,annotate_settings=True)
    paired(original_report,output,output)
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    for seed in s['protocol']['seeds']:
        raw=json.loads((Path(root)/'ppo'/f'seed{seed}/metrics.json').read_text())
        x=np.array([u['packet_start'] for u in raw['updates']]);y=np.array([u['actor_lr'] for u in raw['updates']])
        expected=s['protocol']['configs']['ppo']['actor_lr']*(1-x/s['protocol']['configs']['ppo']['budget'])
        np.testing.assert_allclose(y,expected,rtol=1e-12,atol=1e-15)
        ax.plot(x,y,label=f'Seed{seed}',alpha=.6)
    ax.set(title='PPO actual optimizer rates: eta0 x (1 - packet_start / budget)',xlabel='Training interactions before packet',ylabel='Actor learning rate')
    ax.legend(ncol=5);ax.grid(alpha=.15);annotate(fig,s['protocol'])
    fig.savefig(Path(output)/'learning_rate.png',dpi=150,facecolor='white');plt.close(fig)
    return s


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--original-report',type=Path,default=Path('figures/lunarlander/comparison'))
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    s=build(a.root,a.original_report,a.output_dir)
    print('Rebuilt revised report with explicit setup labels:',s['totals'])


if __name__=='__main__':main()
