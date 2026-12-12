"""Build two dependency-free blog figures from retained metrics and trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from recordings.physical import from_explorer


def four_stages(stages):
    stages=list(stages)
    if len(stages)<4 or stages!=sorted(set(stages)):
        raise ValueError('at least four increasing genuine checkpoints required')
    return [stages[round(i*(len(stages)-1)/3)] for i in range(4)]


def learning_curves(runs,stages):
    """Mean of training-seed evaluation means; sample SD across those means."""
    if len(runs)<2:raise ValueError('at least two training seeds required for sample SD')
    returns=[];seeds=[];evaluation=None
    for run in runs:
        cfg=run['config'];seeds.append(cfg['seed'])
        rows=run['evaluations']
        if [r['train_interactions'] for r in rows]!=stages:
            raise ValueError('every seed must have exactly the declared checkpoint stages')
        signatures=[(r['seeds'],r['mode'],r['cap']) for r in rows]
        if any(s!=signatures[0] for s in signatures):raise ValueError('fixed evaluation protocol required')
        if evaluation is None:evaluation=signatures[0][1:]
        if signatures[0][1:]!=evaluation:raise ValueError('evaluation mode/cap differs across seeds')
        means=[]
        for row in rows:
            values=np.asarray(row['returns'],dtype=float)
            if values.ndim!=1 or len(values)!=len(row['seeds']) or not len(values) or not np.isfinite(values).all():
                raise ValueError('finite per-episode evaluation returns required')
            means.append(float(values.mean()))
        returns.append(means)
    if len(set(seeds))!=len(seeds):raise ValueError('distinct training seeds required')
    values=np.asarray(returns)
    return dict(mean=values.mean(axis=0).tolist(),sd=values.std(axis=0,ddof=1).tolist(),
                seed_means=returns,training_seeds=seeds,evaluation_episodes=len(runs[0]['evaluations'][0]['returns']))


def episode_view(record,episode):
    """Keep actual boundaries/outcomes; export only the geometry used by canvas."""
    m=record.metadata;e=record.episodes[episode];cap=m['evaluation']['cap']
    if m['environment']=='CartPole-v1':
        success=not e.terminated and e.truncated and e.length==cap
        label=('SUCCESS — balanced to the cap' if success else
               'FAILED — balance or track limit' if e.terminated else 'INCOMPLETE — stopped before the cap')
        state=[[round(s['observation'][i],6) for i in (0,2)] for s in e.states]
        geometry={}
    else:
        success=e.outcome=='landed'
        label={'landed':'SUCCESS — landed','crash':'FAILED — crashed',
               'out_of_bounds':'FAILED — out of bounds','timeout':'NOT LANDED — time limit reached',
               'other_termination':'NOT SUCCESSFUL — other termination'}.get(e.outcome,'NOT SUCCESSFUL — '+e.outcome)
        state=[s['poses'] for s in e.states]
        geometry={k:e.render_data[k] for k in ('vertices','terrain','pad','cumulative_rewards')}
    return dict(states=state,actions=list(e.actions),length=e.length,return_=e.return_,seed=e.seed,
        terminated=e.terminated,truncated=e.truncated,outcome=e.outcome,success=success,
        ending=label,cap=cap,geometry=geometry,checkpoint=m['checkpoint'])


def build_task(cache,root,environment):
    cache=Path(cache);root=Path(root);data=json.loads(cache.read_text())
    protocol=json.loads((root/'protocol.json').read_text());stages=protocol.get('stages',protocol.get('checkpoints'))
    snapshots=four_stages(stages);methods={};sources=[];evaluation=None
    for method in protocol['methods']:
        runs=[]
        for seed in protocol['seeds']:
            path=root/method/f'seed{seed}'/'metrics.json';run=json.loads(path.read_text())
            declared=protocol['configs'].get(method,protocol.get('ppo_config') if method=='ppo' else None)
            if declared is None or run['config']!=declared|{'seed':seed}:raise ValueError('run settings differ from declared protocol')
            runs.append(run);sources.append(dict(file=f'{method}/seed{seed}/metrics.json',sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        curve=learning_curves(runs,stages)
        signature=[[(e['seeds'],e['mode'],e['cap'],e.get('action_seed')) for e in r['evaluations']] for r in runs]
        if evaluation is None:evaluation=signature
        if signature!=evaluation:raise ValueError('methods must use matching evaluation mode/cap')
        zero=[r for r in runs if r['config']['seed']==0]
        if len(zero)!=1:raise ValueError('declared episode selection needs training seed 0')
        clips={};notes=set()
        for stage in snapshots:
            record=from_explorer(data,environment,method,0,stage,run=zero[0])
            if len(record.episodes)!=2:raise ValueError('two predetermined saved examples required')
            clips[str(stage)]=[episode_view(record,i) for i in range(2)]
            notes.update(record.metadata.get('capture_notes',[]))
        methods[method]=dict(label=data['methods'][method]['label'],color=data['methods'][method]['color'],
            curve=curve,episodes=clips,settings=zero[0]['config'],architecture=zero[0]['architecture'],
            conventions=zero[0].get('conventions',zero[0].get('objective')),capture_notes=sorted(notes))
    return dict(schema_version=1,environment=environment,stages=stages,snapshots=snapshots,methods=methods,
        study_description=protocol.get('scope',protocol.get('label','Saved benchmark')),
        training_seeds=protocol['seeds'],timestep_seconds=data['timestep_seconds'],ending_hold_ms=1000,
        selection='Episodes: training seed 0; first two saved stochastic evaluations, in original order, including failures. Curves: all declared training seeds and all saved evaluation episodes.',
        spread='Sample SD across training-seed evaluation means; not a confidence interval.',
        sources=dict(trajectory_cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),metrics=sources,
                     protocol_sha256=hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()))


def write_figure(data,path):
    # JSON is inert until parsed; escape HTML to prevent a label ending its script.
    payload=json.dumps(data,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    html=Path(__file__).with_name('blog.html').read_text().replace('__DATA__',payload)
    html=html.replace('__TITLE__',data['environment'])
    with Path(path).open('x') as stream:stream.write(html)


def build(output,**sources):
    output=Path(output)
    if output.exists():raise FileExistsError('choose a new output directory')
    tasks=[('cartpole','CartPole-v1'),('lunar','LunarLander-v3')]
    # Validate both inputs before writing a partial publication bundle.
    data={name:build_task(sources[name+'_cache'],sources[name+'_runs'],env) for name,env in tasks}
    output.mkdir(parents=True)
    for name in data:write_figure(data[name],output/(name+'.html'))
    return data


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    for task in ('cartpole','lunar'):
        for kind in ('cache','runs'):parser.add_argument('--'+task+'-'+kind,type=Path,required=True)
    args=parser.parse_args(argv)
    build(args.output,cartpole_cache=args.cartpole_cache,cartpole_runs=args.cartpole_runs,lunar_cache=args.lunar_cache,lunar_runs=args.lunar_runs)
    print(args.output/'cartpole.html');print(args.output/'lunar.html')


if __name__=='__main__':main()
