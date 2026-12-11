"""Physical-task adapters. Saved-data import/render never steps physics or a model."""
import hashlib
import math
from pathlib import Path
from PIL import Image, ImageDraw
from recordings.core import EpisodeRecord, Recording
from recordings.drawing import canvas


def from_explorer(data, environment, method, training_seed, stage, *, run):
    """Import one snapshot with raw run settings, retaining all declared examples.

    Legacy CartPole rewards use its checked default +1 rule. Legacy Lunar has
    geometry/cumulative rewards, so observations stay unavailable and effective
    ending flags follow the saved outcome. Fresh captures retain observations,
    actual rewards and both ending flags. These distinctions remain in metadata.
    """
    if environment not in ('CartPole-v1','LunarLander-v3'):
        raise ValueError('unsupported physical environment')
    cfg=run['config']
    if cfg['seed']!=training_seed or cfg.get('mode',method)!=method:
        raise ValueError('run settings do not match method/training seed')
    clips=data['traces'][method][str(training_seed)][str(stage)]
    if not clips:raise ValueError('nonempty selected snapshot required')
    step=clips[0]['train_interactions']
    evaluations=[e for e in run['evaluations'] if e['train_interactions']==step]
    if len(evaluations)!=1:raise ValueError('snapshot must match one saved evaluation stage')
    evaluation=evaluations[0];checkpoint=clips[0]['checkpoint'];episodes=[];notes=[]
    for example,trace in enumerate(clips):
        if (trace.get('example',example)!=example or not trace.get('saved_evaluation_matches') or
            trace['train_interactions']!=step or trace['checkpoint']!=checkpoint or
            trace['environment_seed']!=evaluation['seeds'][example] or
            trace['length']!=evaluation['lengths'][example] or
            not math.isclose(trace['return_'],evaluation['returns'][example],abs_tol=1e-9,rel_tol=0)):
            raise ValueError('captured example differs from its saved evaluation')
        actions=tuple(int(a) for a in trace['actions'])
        if environment=='CartPole-v1':
            states=tuple({'observation':list(s)} for s in trace['states'])
            if 'rewards' not in trace:
                if trace['return_']!=len(actions):raise ValueError('legacy CartPole requires default +1 rewards')
                notes.append('Legacy CartPole rewards reconstructed from default +1 rule; total verified.')
            rewards=tuple(trace.get('rewards',[1.]*len(actions)))
            terminated,truncated=trace['terminated'],trace['truncated']
            outcome='physical_termination' if terminated else 'timeout';render_data={}
        else:
            observations=trace.get('observations',[None]*len(trace['poses']))
            if len(observations)!=len(trace['poses']):raise ValueError('observation/pose lengths differ')
            states=tuple(dict(observation=o,poses=list(p)) for o,p in zip(observations,trace['poses']))
            rewards=tuple(trace.get('rewards',[b-a for a,b in zip(trace['cumulative_rewards'],trace['cumulative_rewards'][1:])]))
            outcome=trace['outcome']
            if outcome!=evaluation['outcomes'][example]:raise ValueError('saved outcome differs')
            terminated=trace.get('terminated',outcome!='timeout');truncated=trace.get('truncated',outcome=='timeout')
            render_data={key:trace[key] for key in ('vertices','terrain','pad','cumulative_rewards')}
            if 'observations' not in trace:
                notes.append('Legacy Lunar: observations unavailable; rewards are cumulative differences; effective ending flags derived from saved outcome with termination precedence.')
        e=EpisodeRecord(seed=trace['environment_seed'],states=states,actions=actions,rewards=rewards,
                        terminated=terminated,truncated=truncated,outcome=outcome,render_data=render_data)
        if not math.isclose(e.return_,trace['return_'],abs_tol=1e-9,rel_tol=0):raise ValueError('reconstructed reward sum differs')
        episodes.append(e)
    action_seed=evaluation.get('action_seed',clips[0].get('action_seed'))
    if action_seed is None:raise ValueError('saved action seed required')
    cap=evaluation.get('cap',cfg.get('eval_cap',data.get('cap')))
    if cap is None:raise ValueError('saved evaluation cap required')
    metadata=dict(environment=environment,environment_settings=dict(default_physics=True,default_rewards=True),
        algorithm=method,algorithm_settings=dict(cfg),snapshot_kind='checkpoint',training_seed=training_seed,
        train_interactions=step,checkpoint=checkpoint,timestep_seconds=data['timestep_seconds'],
        label=data['methods'][method]['label'],selection=data['selection'],versions=run.get('versions',{}),
        evaluation=dict(mode=evaluation.get('mode','stochastic'),cap=cap,action_seed=action_seed),
        capture_notes=sorted(set(notes)))
    metadata['training_conventions']=run.get('conventions',run.get('objective',{}))
    metadata['update_counts']={k:clips[0][k] for k in ('actor_updates','critic_updates','cycles') if k in clips[0]}
    return Recording(metadata,tuple(episodes)).validate()


def capture_checkpoint(root, environment, method, training_seed, stage, *, device='cuda'):
    """Optional evaluation replay of a saved checkpoint; no training/optimization.

    Lunar replays all original streams to preserve GPU inference batch shapes;
    CartPole's sequential private stream needs the first two episodes only.
    Both retain the predetermined first examples, including failures.
    """
    import json
    import torch
    from common.networks import CategoricalMLPPolicy
    root=Path(root);folder=root/method/f'seed{training_seed}'
    run=json.loads((folder/'metrics.json').read_text());cfg=run['config']
    if cfg['device']!=device or cfg.get('evaluation_greedy',False):
        raise ValueError('use the saved stochastic evaluation device/configuration')
    matches=[e for e in run['evaluations'] if e['train_interactions']==stage]
    if len(matches)!=1:raise ValueError('choose a genuine saved evaluation stage')
    evaluation=matches[0]
    snapshots=[c for c in run.get('checkpoints',[]) if c['train_interactions']==stage]
    if snapshots:path=snapshots[0]['path']
    elif stage==0:path='initial.pt'
    elif stage==run['evaluations'][-1]['train_interactions']:path='final.pt'
    else:raise ValueError('no checkpoint for selected stage')
    saved=torch.load(folder/path,map_location=device,weights_only=True)
    if saved['train_interactions']!=stage or saved['config']!=cfg:raise ValueError('checkpoint/config mismatch')
    def load_actor(inputs,outputs):
        devices=[torch.cuda.current_device()] if device=='cuda' else []
        # Initialization is immediately replaced by saved weights. Preserve the
        # caller's global RNG even if capture is requested between training jobs.
        with torch.random.fork_rng(devices=devices):
            actor=CategoricalMLPPolicy(inputs,outputs,device=device)
        actor.load_state_dict(saved['actor'])
        return actor
    if environment=='CartPole-v1':
        from cartpole.explorer import trace_actor
        actor=load_actor(4,2)
        traces=trace_actor(actor,evaluation['seeds'][:2],action_seed=evaluation.get('action_seed',900000000+training_seed),include_rewards=True)
        interactions=sum(t['length'] for t in traces)
    elif environment=='LunarLander-v3':
        from lunarlander.explorer import capture_actor
        actor=load_actor(8,4)
        traces,interactions=capture_actor(actor,evaluation,include_observations=True)
    else:raise ValueError('unsupported environment')
    for example,trace in enumerate(traces):
        trace.update(example=example,checkpoint=f'{method}/seed{training_seed}/{path}',train_interactions=stage,saved_evaluation_matches=True)
        for key in ('actor_updates','critic_updates','cycles'):
            if key in evaluation:trace[key]=evaluation[key]
    data=dict(timestep_seconds=.02,cap=cfg.get('eval_cap',500),selection='First two saved evaluation episodes; no score-based selection.',
              methods={method:{'label':method}},traces={method:{str(training_seed):{str(stage):traces}}})
    result=from_explorer(data,environment,method,training_seed,stage,run=run)
    result.metadata['additional_replay_interactions']=interactions
    result.metadata['checkpoint_sha256']=hashlib.sha256((folder/path).read_bytes()).hexdigest()
    return result


def render_cartpole(record, episode, index, size):
    image,draw,(left,top,right,bottom),font=canvas(record,episode,index,size)
    state=record.episodes[episode].states[index]['observation']
    if len(state)!=4:raise ValueError('CartPole rendering needs four recorded observations')
    scale=(right-left)/4.8;x=(left+right)/2+state[0]*scale;y=top+(bottom-top)*.76
    draw.line((left,y+9,right,y+9),fill='#64748b',width=2)
    draw.rectangle((x-20,y-9,x+20,y+8),fill='#4477aa')
    length=min(scale,(bottom-top)*.64)
    draw.line((x,y,x+math.sin(state[2])*length,y-math.cos(state[2])*length),fill='#b45f37',width=7)
    draw.ellipse((x-4,y-4,x+4,y+4),fill='#18212d')
    return image


def render_lunarlander(record, episode, index, size):
    image,draw,(left,top,right,bottom),font=canvas(record,episode,index,size)
    e=record.episodes[episode];poses=e.states[index]['poses'];static=e.render_data
    width=min(right-left,(bottom-top)*1.5);height=width/1.5
    world=Image.new('RGB',(max(1,int(width)),max(1,int(height))),'#101b2c');scene=ImageDraw.Draw(world)
    scale=world.width/20
    def point(x,y):return (x*scale,world.height-y*scale)
    scene.polygon([(0,world.height),*[point(*p) for p in static['terrain']],(world.width,world.height)],fill='#526073')
    a,b,ground=static['pad']
    for x in (a,b):
        px,py=point(x,ground);scene.line((px,py,px,py-12),fill='#b9d7c5',width=2)
        scene.polygon([(px,py-12),(px+7,py-9),(px,py-6)],fill='#b9d7c5')
    def transform(body,v):
        x,y,angle=poses[3*body:3*body+3]
        return point(x+math.cos(angle)*v[0]-math.sin(angle)*v[1],y+math.sin(angle)*v[0]+math.cos(angle)*v[1])
    if index<e.length and e.actions[index]==2:
        scene.polygon([transform(0,v) for v in [(0,-.3),(-.14,-1.05),(.14,-.65)]],fill='#ffb54d')
    for body,vertices in enumerate(static['vertices']):
        scene.polygon([transform(body,v) for v in vertices],fill='#d6deea' if body==0 else '#9babbc',outline='#ee7733')
    if poses[1]>13.333:scene.text((5,3),'Above viewport',fill='white',font=font)
    image.paste(world,(int((left+right-world.width)/2),int(top)))
    return image
