"""Noninteractive capture/import and saved-data-only GIF export."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from recordings import load_recording, save_recording, export_gif


def renderer(record):
    environment=record.metadata['environment']
    if environment=='Gridworld':
        from recordings.gridworld import render_episode
        return render_episode
    from recordings.physical import render_cartpole, render_lunarlander
    return {'CartPole-v1':render_cartpole,'LunarLander-v3':render_lunarlander}[environment]


def import_snapshot(cache,run_root,environment,method,seed,stage):
    from recordings.physical import from_explorer
    cache=Path(cache);metrics=Path(run_root)/method/f'seed{seed}'/'metrics.json'
    record=from_explorer(json.loads(cache.read_text()),environment,method,seed,stage,
                         run=json.loads(metrics.read_text()))
    record.metadata['sources']={
        'trajectory_cache':{'file':cache.name,'sha256':hashlib.sha256(cache.read_bytes()).hexdigest()},
        'run_metrics':{'file':f'{method}/seed{seed}/metrics.json','sha256':hashlib.sha256(metrics.read_bytes()).hexdigest()}}
    return record


def grid_fixture(name,*,episodes=64,device='cuda',remaining=8):
    from gridworld.model import Gridworld
    from gridworld.figures import safe_route_policy
    from gridworld.policy import TabularSoftmaxPolicy
    from recordings.gridworld import capture_gridworld
    world=Gridworld()
    policy=(safe_route_policy(world,device=device) if name=='safe_route' else
            TabularSoftmaxPolicy({s:[0.]*4 for s in world.states() if not world.is_terminal(s)},device=device))
    return capture_gridworld(world,policy,seeds=range(episodes),remaining=remaining,
        algorithm=name+'_fixture',label=f'{name.replace("_"," ").title()} fixture; no training')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    grid=sub.add_parser('capture-gridworld',help='evaluate a fixed fixture; no fitting')
    grid.add_argument('--policy',choices=['uniform','safe_route'],default='safe_route')
    grid.add_argument('--episodes',type=int,default=64)
    grid.add_argument('--remaining',type=int,default=8)
    grid.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    grid.add_argument('--output',type=Path,required=True)
    for name in ('import-explorer','capture-checkpoint'):
        p=sub.add_parser(name)
        p.add_argument('--environment',choices=['CartPole-v1','LunarLander-v3'],required=True)
        p.add_argument('--run-root',type=Path,required=True)
        p.add_argument('--method',required=True)
        p.add_argument('--training-seed',type=int,required=True)
        p.add_argument('--stage',type=int,required=True)
        p.add_argument('--output',type=Path,required=True)
        if name=='import-explorer':p.add_argument('--cache',type=Path,required=True)
        else:p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    episode=sub.add_parser('episode',help='draw saved states only')
    episode.add_argument('record',type=Path)
    episode.add_argument('--episode',type=int,default=0)
    episode.add_argument('--stride',type=int,default=4)
    episode.add_argument('--speed',type=float,default=1.)
    episode.add_argument('--hold-ms',type=int,default=400)
    aggregate=sub.add_parser('aggregate',help='Gridworld fixed-policy evaluation prefixes')
    aggregate.add_argument('record',type=Path)
    aggregate.add_argument('--counts',type=int,nargs='+')
    progress=sub.add_parser('progress',help='genuinely matched checkpoint distributions')
    progress.add_argument('records',type=Path,nargs='+')
    for p,w,h in ((episode,480,320),(aggregate,760,440),(progress,960,720)):
        p.add_argument('--output',type=Path,required=True)
        p.add_argument('--width',type=int,default=w);p.add_argument('--height',type=int,default=h)
        if p is not episode:p.add_argument('--frame-ms',type=int,default=1000)
    args=parser.parse_args(argv)
    try:
        # Refuse overwrite before expensive evaluation/import work.
        if args.output.exists() or (args.command in ('episode','aggregate','progress') and Path(str(args.output)+'.json').exists()):
            raise FileExistsError(args.output)
        if args.command=='capture-gridworld':
            record=grid_fixture(args.policy,episodes=args.episodes,device=args.device,remaining=args.remaining)
            save_recording(record,args.output)
        elif args.command=='import-explorer':
            save_recording(import_snapshot(args.cache,args.run_root,args.environment,args.method,args.training_seed,args.stage),args.output)
        elif args.command=='capture-checkpoint':
            from recordings.physical import capture_checkpoint
            save_recording(capture_checkpoint(args.run_root,args.environment,args.method,args.training_seed,args.stage,device=args.device),args.output)
        elif args.command=='episode':
            record=load_recording(args.record)
            export_gif(record,renderer(record),args.output,episode=args.episode,width=args.width,height=args.height,
                       stride=args.stride,speed=args.speed,hold_ms=args.hold_ms)
        elif args.command=='aggregate':
            from recordings.gridworld import export_aggregate
            export_aggregate(load_recording(args.record),args.output,counts=args.counts,width=args.width,height=args.height,frame_ms=args.frame_ms)
        else:
            from recordings.progress import export_progress
            groups=defaultdict(list)
            for path in args.records:
                record=load_recording(path);groups[record.metadata['algorithm']].append(record)
            export_progress(groups,args.output,width=args.width,height=args.height,frame_ms=args.frame_ms)
    except (ValueError,KeyError,IndexError,OSError) as error:
        parser.exit(2,f'{args.command}: {error}\n')
    print(args.output)


if __name__=='__main__':main()
