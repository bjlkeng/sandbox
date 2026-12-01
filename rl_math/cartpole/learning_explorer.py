"""Genuine saved training stages for all seven algorithms; no invented history."""
import argparse
import json
from pathlib import Path
import torch
from cartpole.explorer import trace_actor,write_page
from cartpole.learning_demo import METHODS
from cartpole.visuals import load_actor


def collect(root,device='cuda'):
    root=Path(root);protocol=json.loads((root/'protocol.json').read_text())
    stages=protocol['checkpoints']
    data=dict(schema_version=2,timestep_seconds=.02,cap=500,seeds=protocol['seeds'],stages=stages,
        selection=protocol['selection'],scope=protocol['scope'],methods={},traces={})
    for mode in protocol['methods']:
        label,color=METHODS[mode];data['methods'][mode]=dict(label=label,color=color);data['traces'][mode]={}
        for seed in protocol['seeds']:
            path=root/mode/f'seed{seed}';raw=json.loads((path/'metrics.json').read_text())
            if raw['config']['device']!=device or raw['config']['evaluation_greedy']:
                raise ValueError('match the saved stochastic evaluation device/settings')
            snapshots={c['train_interactions']:c for c in raw['checkpoints']}
            evaluations={e['train_interactions']:e for e in raw['evaluations']}
            if sorted(snapshots)!=stages or sorted(evaluations)!=stages:raise ValueError('incomplete stage history')
            data['traces'][mode][str(seed)]={}
            for stage in stages:
                snapshot=snapshots[stage];evaluation=evaluations[stage]
                actor,checkpoint=load_actor(path/snapshot['path'],device)
                if checkpoint['train_interactions']!=stage:raise ValueError('checkpoint/stage mismatch')
                traces=trace_actor(actor,evaluation['seeds'][:2],action_seed=900000000+seed)
                if ([t['return_'] for t in traces]!=evaluation['returns'][:2] or
                    [t['length'] for t in traces]!=evaluation['lengths'][:2]):raise ValueError('animation differs from evaluation')
                for example,trace in enumerate(traces):
                    trace.update(example=example,checkpoint=f'{mode}/seed{seed}/'+snapshot['path'],
                        train_interactions=stage,actor_updates=snapshot['actor_updates'],cycles=snapshot['cycles'],saved_evaluation_matches=True)
                data['traces'][mode][str(seed)][str(stage)]=traces
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--figure-dir',type=Path,default=Path('figures/cartpole/ppo/demo'));parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    if args.output_dir.exists():parser.error('use a new output directory')
    if args.replay:data=json.loads(args.root.read_text())
    else:
        torch.set_num_threads(1);data=collect(args.root,args.device)
    summary=args.figure_dir/'summary.json'
    if summary.exists():data['chart_bounds']=json.loads(summary.read_text())['chart_bounds']
    output=write_page(data,args.output_dir,args.figure_dir,template=Path(__file__).with_name('learning_explorer.html'))
    print('Saved stage explorer:',output,flush=True)

if __name__=='__main__':main()
