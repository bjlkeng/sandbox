"""The two signs of PPO clipping, evaluated through the actual loss helper."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from algorithms.ppo import clipped_surrogate


def generate(output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=False)
    ratios=torch.linspace(.3,1.7,281,dtype=torch.float64)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    curves=[]
    for ax,advantage in zip(axes,(2.,-2.)):
        terms=clipped_surrogate((.5*ratios).log(),torch.full_like(ratios,.5).log(),torch.full_like(ratios,advantage))
        ax.plot(ratios.numpy(),(ratios*advantage).numpy(),color='.6',linestyle='--',label='Unclipped r A')
        ax.plot(ratios.numpy(),terms.numpy(),color='#4477aa',linewidth=2,label='PPO min surrogate')
        ax.axvspan(.8,1.2,color='.8',alpha=.25)
        ax.axvline(1,color='.6',linewidth=.8)
        ax.set(xlabel='Probability ratio: new / old',ylabel='Surrogate contribution (maximize)',title=f'Fixed advantage A = {advantage:+g}')
        ax.grid(alpha=.15);ax.legend(fontsize=8)
        curves.append(dict(advantage=advantage,surrogate=terms.tolist()))
    fig.suptitle('PPO-Clip: removes incentives, not a hard probability/KL constraint; epsilon = .2',fontsize=11)
    fig.savefig(output/'surrogate.png',dpi=150,facecolor='white');plt.close(fig)
    (output/'surrogate.json').write_text(json.dumps(dict(ratios=ratios.tolist(),clip_range=.2,curves=curves),indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,required=True)
    generate(parser.parse_args().output_dir)
