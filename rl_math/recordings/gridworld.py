"""Frozen Gridworld capture and saved-data-only episode/aggregate views."""
import platform
import numpy as np
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
from recordings.core import EpisodeRecord, Recording, record_digest
from recordings.gif import write_frames, _duration


def capture_gridworld(world,policy,*,seeds,gamma=.95,remaining=None,reward_noise_std=0.,
                      algorithm='frozen_policy',label='Frozen policy fixture; no training',
                      checkpoint=None,training_seed=None,train_interactions=None,timestep_seconds=.25):
    """Snapshot existing policy/value fields and fresh seeded evaluation episodes.

    This never optimizes a policy. Caller-supplied trained snapshots may name a
    real checkpoint/count; default fixtures explicitly have no training history.
    Sampling/value calculations stay on the policy device, then detach to JSON.
    """
    import torch
    from gridworld.model import State, Action
    from gridworld.sampling import sample_episode
    from gridworld.values import evaluate_policy
    if remaining is None:remaining=world.horizon
    if type(remaining) is not int or not 0<=remaining<=world.horizon:raise ValueError('remaining horizon out of range')
    seeds=list(seeds)
    if not seeds or any(type(s) is not int or s<0 for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError('distinct nonnegative evaluation seeds required')
    with torch.no_grad():
        values=evaluate_policy(world,policy,gamma)
        def state_data(state):
            return dict(cell=list(state.cell),remaining=state.remaining,value=float(values.v[state]),
                        probabilities=None if world.is_terminal(state) else policy.probabilities(state).detach().cpu().tolist())
        rows,cols=len(world.layout),len(world.layout[0])
        value_grid=[[None]*cols for _ in range(rows)];prob_grid=[[None]*cols for _ in range(rows)]
        for cell in world.cells:
            r,c=cell;entry=state_data(State(cell,remaining))
            value_grid[r][c]=entry['value'];prob_grid[r][c]=entry['probabilities']
        episodes=[]
        for seed in seeds:
            observed=sample_episode(world,policy,seed=seed,reward_noise_std=reward_noise_std)
            states=[observed.steps[0].state]+[s.next_state for s in observed.steps]
            episodes.append(EpisodeRecord(seed=seed,states=tuple(state_data(s) for s in states),
                actions=tuple(tuple(Action).index(s.action) for s in observed.steps),rewards=tuple(observed.rewards()),
                terminated=True,truncated=False,outcome=observed.end_reason))
    settings={k:getattr(world,k) for k in ('layout','horizon','slip','step_reward','goal_reward','hazard_penalty')}
    settings['layout']=list(world.layout)
    metadata=dict(environment='Gridworld',environment_settings=settings,algorithm=algorithm,
        algorithm_settings=dict(gamma=gamma,reward_noise_std=reward_noise_std),
        snapshot_kind='checkpoint' if checkpoint is not None else 'frozen_policy',checkpoint=checkpoint,
        training_seed=training_seed,train_interactions=train_interactions,label=label,
        selection='All declared evaluation seeds, in supplied order; no score-based selection.',
        timestep_seconds=timestep_seconds,time_units='display seconds per discrete transition',
        evaluation=dict(mode='stochastic',cap=world.horizon,action_seed=None),
        versions=dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__)),
        device=str(values.start_return.device))
    overlays=dict(remaining=remaining,values=value_grid,probabilities=prob_grid,
                  exact_start_return=float(values.start_return),action_order=['NORTH','EAST','SOUTH','WEST'])
    return Recording(metadata,tuple(episodes),overlays).validate()


def occupancy(record,*,episodes=None,remaining=None):
    """Fraction of ALL selected episodes at a specified remaining-time state.

    Early-ended episodes contribute zero mass, not an invented absorbing path.
    A goal reached exactly at this horizon is an observed terminal state.
    """
    record.validate()
    if record.metadata['environment']!='Gridworld':raise ValueError('Gridworld record required')
    h=record.overlays['remaining'] if remaining is None else remaining
    horizon=record.metadata['environment_settings']['horizon']
    if type(h) is not int or not 0<=h<=horizon:raise ValueError('remaining horizon out of range')
    count=len(record.episodes) if episodes is None else episodes
    if type(count) is not int or not 1<=count<=len(record.episodes):raise ValueError('episode prefix out of range')
    layout=record.metadata['environment_settings']['layout']
    counts=np.zeros((len(layout),len(layout[0])),dtype=int);ended=0
    for e in record.episodes[:count]:
        states=[s for s in e.states if s['remaining']==h]
        if len(states)>1:raise ValueError('a finite-horizon episode cannot visit the same remaining time twice')
        if states:
            r,c=states[0]['cell'];counts[r,c]+=1
        else:ended+=1
    return dict(counts=counts.tolist(),fraction=(counts/count).tolist(),denominator=count,
                observed=int(counts.sum()),ended_before=ended,remaining=h)


def _board(ax,layout,*,terrain=False):
    colors={'#':'#344054','H':'#fde8df','G':'#d9f0e6','S':'#e1edf9','.':'white'}
    for r,row in enumerate(layout):
        for c,ch in enumerate(row):
            ax.add_patch(Rectangle((c-.5,r-.5),1,1,facecolor=colors[ch] if terrain or ch=='#' else 'none',edgecolor='#98a2b3',lw=.7))
            if ch in 'SHG':ax.text(c-.4,r-.32,ch,fontsize=8,color='#18212d')
    ax.set_xlim(-.5,len(layout[0])-.5);ax.set_ylim(len(layout)-.5,-.5)
    ax.set_xticks(range(len(layout[0])));ax.set_yticks(range(len(layout)));ax.set_aspect('equal')
    ax.tick_params(labelsize=7)


def _image(fig,size):
    canvas=FigureCanvasAgg(fig);canvas.draw()
    result=Image.fromarray(np.asarray(canvas.buffer_rgba()).copy()).convert('RGB')
    if result.size!=size:raise ValueError('unexpected figure dimensions')
    fig.clear()
    return result


def render_episode(record,episode,index,size):
    width,height=size
    if width<320 or height<240:raise ValueError('Gridworld drawings need at least320x240 pixels')
    e=record.episodes[episode];state=e.states[index];m=record.metadata;cfg=m['environment_settings']
    fig=Figure(figsize=(width/100,height/100),dpi=100,layout='constrained',facecolor='white')
    ax=fig.subplots();_board(ax,cfg['layout'],terrain=True)
    path=[s['cell'] for s in e.states[:index+1]]
    ax.plot([c for r,c in path],[r for r,c in path],color='#4477aa',lw=2,alpha=.65)
    ax.scatter([state['cell'][1]],[state['cell'][0]],s=75,color='#ee7733',zorder=5)
    title=f"{m['label']} | seed {e.seed} | step {index}/{e.length}, remaining {state['remaining']}\n"
    title+=f"return {sum(e.rewards[:index]):.1f}/{e.return_:.1f}; "+(e.outcome if index==e.length else 'in progress')
    fig.suptitle(title,fontsize=10)
    ax.set_xlabel(f"horizon={cfg['horizon']}; slip={cfg['slip']:g}; gamma={m['algorithm_settings']['gamma']:g}\n{m['label']}",fontsize=8)
    return _image(fig,size)


def render_aggregate(record,episode_count,size):
    width,height=size
    if width<600 or height<360:raise ValueError('aggregate drawings need at least600x360 pixels')
    stats=occupancy(record,episodes=episode_count);h=stats['remaining'];m=record.metadata;layout=m['environment_settings']['layout']
    fig=Figure(figsize=(width/100,height/100),dpi=100,layout='constrained',facecolor='white')
    axes=fig.subplots(1,2)
    frequency=np.array(stats['fraction']);mask=np.array([[ch=='#' for ch in row] for row in layout])
    image=axes[0].imshow(np.ma.array(frequency,mask=mask),vmin=0,vmax=1,cmap='viridis')
    _board(axes[0],layout)
    for r,c in zip(*np.nonzero(stats['counts'])):axes[0].text(c,r,f"{stats['counts'][r][c]}/{episode_count}",ha='center',va='center',fontsize=8,color='white' if frequency[r,c]<.5 else 'black')
    axes[0].set_title(f'Visitation at remaining={h}',fontsize=10)
    fig.colorbar(image,ax=axes[0],fraction=.05,label='Fraction of all selected episodes')
    values=np.array([[np.nan if v is None else v for v in row] for row in record.overlays['values']])
    limit=max(1.,float(np.nanmax(np.abs(values))))
    image=axes[1].imshow(np.ma.masked_invalid(values),vmin=-limit,vmax=limit,cmap='coolwarm')
    _board(axes[1],layout)
    directions=[(-1,0),(0,1),(1,0),(0,-1)]
    for r,row in enumerate(record.overlays['probabilities']):
        for c,prob in enumerate(row):
            if prob is not None:
                for p,(dr,dc) in zip(prob,directions):
                    if p>.02:axes[1].annotate('',xy=(c+dc*.4*p,r+dr*.4*p),xytext=(c,r),arrowprops=dict(arrowstyle='->',color='#18212d',lw=.5+float(p),mutation_scale=2+4*float(p),shrinkA=0,shrinkB=0))
            if np.isfinite(values[r,c]):axes[1].text(c,r+.3,f'{values[r,c]:.1f}',ha='center',fontsize=8)
    axes[1].set_title(f'Exact V / policy at remaining={h}',fontsize=10)
    fig.colorbar(image,ax=axes[1],fraction=.05,label='Discounted value')
    cfg=m['environment_settings']
    fig.suptitle(f"{m['label']} | {episode_count} evaluation episodes accumulated\n{stats['observed']} observed at this horizon; {stats['ended_before']} ended earlier; denominator={episode_count}",fontsize=10)
    fig.supxlabel(f"Fixed policy; no training progress. Arrow length = action probability.\nH={cfg['horizon']}, slip={cfg['slip']:g}, gamma={m['algorithm_settings']['gamma']:g}; per-step={cfg['step_reward']:g}, goal={cfg['goal_reward']:g}, hazard={cfg['hazard_penalty']:g}",fontsize=8)
    return _image(fig,size)


def export_aggregate(record,path,*,counts=None,width=760,height=440,frame_ms=1000):
    if counts is None:counts=sorted({1,min(4,len(record.episodes)),min(16,len(record.episodes)),len(record.episodes)})
    if not counts or list(counts)!=sorted(set(counts)):raise ValueError('increasing distinct episode prefixes required')
    for count in counts:occupancy(record,episodes=count)
    frames=[render_aggregate(record,n,(width,height)) for n in counts]
    return write_frames(frames,[_duration(frame_ms)]*len(frames),path,
        dict(clock='evaluation_episodes',recording_sha256=record_digest(record),episode_prefixes=list(counts),
             remaining=record.overlays['remaining'],statistics=[occupancy(record,episodes=n) for n in counts],
             metadata=record.metadata,timing='Presentation delay per evaluation prefix; fixed policy, not training.'))
