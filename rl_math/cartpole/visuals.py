"""Fixed-checkpoint policy slices and representative recordings; no retraining.

Selection is declared independently of outcomes: seed0 for every method's final
slice; before/after full-return and GAE seed0 on evaluation seeds2000000000/1.
All recordings are retained, including failures. GIFs/checkpoints remain ignored.
"""
import argparse
import json
import os
from pathlib import Path
import platform

import gymnasium as gym
import numpy as np
from PIL import Image, __version__ as pillow_version
import torch

from common.networks import CategoricalMLPPolicy
from cartpole.comparison import METHODS


def load_actor(path,device='cuda'):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    actor=CategoricalMLPPolicy(4,2,device=device)
    actor.load_state_dict(checkpoint['actor']);actor.eval()
    return actor,checkpoint


@torch.no_grad()
def policy_grid(actor,*,resolution=81):
    if type(resolution) is not int or resolution < 2:
        raise ValueError('resolution must be an integer of at least two')
    angles=np.linspace(-.209,.209,resolution)
    velocities=np.linspace(-2.,2.,resolution)
    angle,velocity=np.meshgrid(angles,velocities)
    observations=np.column_stack((np.zeros(angle.size),np.zeros(angle.size),angle.ravel(),velocity.ravel()))
    probability=actor.probabilities(torch.tensor(observations,dtype=torch.float32))[:,1]
    return angles,velocities,probability.cpu().numpy().reshape(angle.shape)


@torch.no_grad()
def record_actor(actor,path,seeds,*,action_seed=900000000):
    os.environ.setdefault('SDL_VIDEODRIVER','dummy')
    generator=torch.Generator(device=next(actor.parameters()).device).manual_seed(action_seed)
    records=[]
    with gym.make('CartPole-v1',render_mode='rgb_array') as env:
        for seed in seeds:
            observation,_=env.reset(seed=seed);frames=[];total=0.;length=0
            frames.append(Image.fromarray(env.render()).resize((480,320)))
            while True:
                p=actor.probabilities(observation)
                action=int(torch.multinomial(p,1,generator=generator).item())
                observation,reward,terminated,truncated,_=env.step(action)
                total+=float(reward);length+=1
                if length%4==0 or terminated or truncated:frames.append(Image.fromarray(env.render()).resize((480,320)))
                if terminated or truncated:break
            palette=frames[0].convert('P',palette=Image.Palette.ADAPTIVE,colors=64)
            indexed=[f.quantize(palette=palette,dither=Image.Dither.NONE) for f in frames]
            filename=f'{path.name}-env{seed}.gif'
            indexed[0].save(path.parent/filename,save_all=True,append_images=indexed[1:],duration=80,loop=0,disposal=2)
            # Keep a static endpoint for the versioned notebook; recordings stay ignored.
            frames[-1].save(path.parent/filename.replace('.gif', '-last.png'))
            records.append({'file':filename,'environment_seed':seed,'action_seed':action_seed,
                            'return':total,'length':length,'terminated':bool(terminated),'truncated':bool(truncated),
                            'frame_count':len(frames),'frame_stride':4,'duration_ms':80,'mode':'stochastic'})
    return records


def generate(root,output_dir,device='cuda'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(1)
    root,output=Path(root),Path(output_dir);output.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True,layout='constrained')
    metadata={'selection':'seed0 every method; final checkpoint100000; recordings full_return/gae before+after on fixed first two evaluation seeds',
              'fixed_inputs':{'cart_position':0.,'cart_velocity':0.},'device':device,'slices':{},'recordings':[]}
    for ax,(mode,(label,_)) in zip(axes.flat,METHODS.items()):
        actor,checkpoint=load_actor(root/mode/'seed0/final.pt',device)
        angles,velocities,probability=policy_grid(actor)
        image=ax.imshow(probability,origin='lower',extent=[angles[0],angles[-1],velocities[0],velocities[-1]],
                        vmin=0,vmax=1,aspect='auto',cmap='viridis')
        if probability.min()<.5<probability.max():ax.contour(angles,velocities,probability,levels=[.5],colors='white',linewidths=.7)
        ax.set_title(label+'; seed 0');ax.set_xlabel('Pole angle (radians)');ax.set_ylabel('Pole angular velocity (rad/s)')
        metadata['slices'][mode]={'checkpoint':f'{mode}/seed0/final.pt','train_interactions':checkpoint['train_interactions'],
                                  'angles':angles.tolist(),'velocities':velocities.tolist(),'probability_right':probability.tolist()}
    fig.colorbar(image,ax=list(axes.flat),label='Probability of action 1 (push right)')
    fig.suptitle('CartPole policy slices: fixed cart position = 0, velocity = 0; final 100,000 interactions\nWhite contour: p(right) = .5; slices hide dependence on the fixed inputs',fontsize=12)
    fig.savefig(output/'policy_slices.png',dpi=150,facecolor='white');plt.close(fig)
    for mode in ('full_return','gae'):
        for stage in ('initial','final'):
            actor,checkpoint=load_actor(root/mode/f'seed0/{stage}.pt',device)
            clips=record_actor(actor,output/f'{mode}-{stage}',[2000000000,2000000001])
            for clip in clips:clip.update(method=mode,stage=stage,checkpoint=f'{mode}/seed0/{stage}.pt',train_interactions=checkpoint['train_interactions'])
            metadata['recordings'].extend(clips)
            # Same GPU/checkpoint/seeds/action stream must replay its saved evaluation.
            raw=json.loads((root/mode/'seed0/metrics.json').read_text())
            expected=raw['evaluations'][0 if stage=='initial' else -1]['returns'][:2]
            replay_matches = [c['return'] for c in clips] == expected
            for clip in clips:
                clip['saved_evaluation_matches'] = replay_matches
            # Moving weights between CPU/CUDA need not reproduce action draws exactly.
            if device == checkpoint['config']['device'] and not replay_matches:
                raise ValueError('recording differs from the saved matched evaluation')
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout='constrained')
    for ax, clip in zip(axes.flat, metadata['recordings']):
        ax.imshow(Image.open(output/clip['file'].replace('.gif', '-last.png')))
        ending = 'physical termination' if clip['terminated'] else '500-step cap'
        ax.set_title(f"{clip['method']} / {clip['stage']}\nseed {clip['environment_seed']}; return {clip['return']:.0f}\n{ending}", fontsize=9)
        ax.set_axis_off()
    fig.suptitle('Last frames of all eight fixed-selection recordings, including failures')
    fig.savefig(output/'recording_endpoints.png', dpi=150, facecolor='white')
    plt.close(fig)
    import pygame
    metadata['versions']={'python': platform.python_version(), 'torch':torch.__version__,
                          'gymnasium':gym.__version__,'numpy':np.__version__,
                          'pygame':pygame.version.ver,'pillow':pillow_version}
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    print('Saved policy slices and',len(metadata['recordings']),'fixed-selection GIFs; no retraining.')
    return metadata


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=parser.parse_args(argv);generate(args.root,args.output_dir,args.device)

if __name__=='__main__':main()
