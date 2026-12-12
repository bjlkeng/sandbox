"""Capture exact saved-policy evaluations; replay recorded Box2D geometry offline."""
import argparse
import base64
import gzip
import json
from pathlib import Path
from common.networks import CategoricalMLPPolicy
from lunarlander.evaluation import evaluate
from lunarlander.report import METHODS


def capture_actor(actor, evaluation, examples=2, *, include_observations=False):
    """Replay ALL evaluation streams so GPU batch shapes match the original.

    Keep the first two predetermined episodes; other streams are still stepped
    and sampled, preserving the exact inference batches used during training.
    include_observations also retains actual rewards/flags and state vectors;
    its default leaves the historical explorer payload unchanged.
    """
    traces=[dict(environment_seed=seed,poses=[],actions=[],cumulative_rewards=[0.])
            for seed in evaluation['seeds'][:examples]]
    def observer(i,env,action,reward,info):
        if i>=len(traces):return
        trace=traces[i];raw=env.unwrapped;bodies=[raw.lander,*raw.legs]
        if include_observations:
            trace.setdefault('observations',[]).append(info['observation'])
            trace['terminated'],trace['truncated']=info['terminated'],info['truncated']
            if action is not None:trace.setdefault('rewards',[]).append(float(reward))
        if action is None:
            trace['vertices']=[[[float(x),float(y)] for x,y in body.fixtures[0].shape.vertices] for body in bodies]
            trace['terrain']=[[float(x),float(y)] for poly in raw.sky_polys for x,y in poly[:2]]
            trace['pad']=[raw.helipad_x1,raw.helipad_x2,raw.helipad_y]
        else:
            trace['actions'].append(action)
            trace['cumulative_rewards'].append(trace['cumulative_rewards'][-1]+reward)
        trace['poses'].append([round(float(v),6) for body in bodies for v in (*body.position,body.angle)])
    result=evaluate(actor,evaluation['seeds'],action_seed=evaluation['action_seed'],
                    greedy=evaluation['mode']=='greedy',cap=evaluation['cap'],observer=observer)
    for key in ('returns','lengths','outcomes','rates'):
        if result[key]!=evaluation[key]:raise ValueError(f'captured evaluation mismatch: {key}')
    for i,trace in enumerate(traces):
        trace.update(return_=result['returns'][i],length=result['lengths'][i],outcome=result['outcomes'][i],
                     saved_evaluation_matches=True)
        if len(trace['poses'])!=trace['length']+1 or trace['cumulative_rewards'][-1]!=trace['return_']:
            raise ValueError('capture frame/reward accounting mismatch')
    return traces,result['interactions']


def collect(root, device='cuda'):
    import torch
    root=Path(root);p=json.loads((root/'protocol.json').read_text())
    torch.set_num_threads(1)
    data=dict(schema_version=1,seeds=p['seeds'],stages=p['stages'],timestep_seconds=.02,
              methods={m:dict(label=METHODS[m][0],color=METHODS[m][1]) for m in p['methods']},
              selection=p['selection'],traces={},replay_interactions=0)
    for mode in p['methods']:
        data['traces'][mode]={}
        for seed in p['seeds']:
            folder=root/mode/f'seed{seed}'
            raw=json.loads((folder/'metrics.json').read_text())
            if raw['status']!='complete' or raw['config']!=p['configs'][mode]|{'seed':seed}:
                raise ValueError('capture requires a complete run matching the frozen protocol')
            if ([e['train_interactions'] for e in raw['evaluations']]!=p['stages'] or
                [c['train_interactions'] for c in raw['checkpoints']]!=p['stages']):
                raise ValueError('incomplete evaluation/checkpoint history')
            snapshots={c['train_interactions']:c for c in raw['checkpoints']}
            data['traces'][mode][str(seed)]={}
            for evaluation in raw['evaluations']:
                stage=evaluation['train_interactions']
                checkpoint=torch.load(folder/snapshots[stage]['path'],map_location=device,weights_only=True)
                if checkpoint['config']!=raw['config'] or checkpoint['train_interactions']!=stage:
                    raise ValueError('checkpoint/config mismatch')
                if raw['config']['device']!=device:raise ValueError('replay on the saved evaluation device')
                actor=CategoricalMLPPolicy(8,4,device=device);actor.load_state_dict(checkpoint['actor'])
                traces,interactions=capture_actor(actor,evaluation)
                data['replay_interactions']+=interactions
                for i,trace in enumerate(traces):
                    trace.update(example=i,train_interactions=stage,actor_updates=evaluation['actor_updates'],
                        critic_updates=evaluation['critic_updates'],cycles=evaluation['cycles'],
                        checkpoint=f'{mode}/seed{seed}/'+snapshots[stage]['path'])
                data['traces'][mode][str(seed)][str(stage)]=traces
            print(f'Captured {mode} seed{seed}: all {len(p["stages"])} genuine stages',flush=True)
    return data


def write_page(data, output_dir, figure_dir):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=False)
    (output/'trajectories.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    payload=base64.b64encode(gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0)).decode()
    html=Path(__file__).with_name('explorer.html').read_text().replace('__TRAJECTORIES__',payload)
    if 'setup_configs' in data:
        # A final-stage marker can extend a pixel beyond the newly labeled plot.
        html=html.replace('</style>','.chart-wrap { overflow:hidden; }\n</style>',1)
        from html import escape
        from lunarlander.settings import setup_rows
        keys,rows=setup_rows({'configs':data['setup_configs'],'methods':list(data['methods'])})
        header='<tr><th>Setting</th>'+''.join('<th>'+escape(data['methods'][k]['label'])+'</th>' for k in keys)+'</tr>'
        body=''.join('<tr><th>'+escape(label)+'</th>'+''.join('<td>'+escape(v)+'</td>' for v in values)+'</tr>' for label,values in rows)
        from lunarlander.settings import actor_rate_label
        c=data['setup_configs']
        brief=(f"gamma {c['ppo']['gamma']:g}; GAE/PPO lambda {c['ppo']['gae_lambda']:g}; MC {c['baseline']['num_envs']} complete episodes/packet; "
               f"PPO {c['ppo']['num_envs']} x {c['ppo']['rollout_length']}, minibatch {c['ppo']['minibatch_size']}, actor LR {actor_rate_label(c['ppo'])}, entropy {c['ppo']['entropy_coefficient']:g}.")
        block='<p class="muted">'+escape(brief)+'</p><details><summary>All revised setup settings (combined changes)</summary><div style="overflow-x:auto"><table style="font-size:.85rem;border-spacing:12px 6px;text-align:left">'+header+body+'</table></div></details>'
        comparison=Path(figure_dir)/'before_after.png'
        if comparison.exists():
            image='data:image/png;base64,'+base64.b64encode(comparison.read_bytes()).decode()
            block+='<section><h2>Original and revised setups</h2><p class="muted">Same five seed labels, training budgets and stochastic evaluation. Several settings changed together; this comparison does not isolate their individual effects.</p><img class="chart" src="'+image+'" alt="Original versus revised learning curves for all three methods, with setup parameters printed on the figure."></section>'
        html=html.replace('</header>','</header>'+block,1).replace('<h1>Watch policies learn</h1>','<h1>LunarLander · revised setup</h1>')
    for token,name in (('__LEARNING_IMAGE__','learning.png'),('__SEED_IMAGE__','seeds.png'),('__OUTCOME_IMAGE__','outcomes.png')):
        html=html.replace(token,'data:image/png;base64,'+base64.b64encode((Path(figure_dir)/name).read_bytes()).decode())
    path=output/'lunarlander-explorer.html';path.write_text(html)
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--figure-dir',type=Path,default=Path('figures/lunarlander/comparison'))
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda');parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    data=json.loads(args.root.read_text()) if args.replay else collect(args.root,args.device)
    if not args.replay:
        protocol=json.loads((args.root/'protocol.json').read_text())
        if protocol.get('schema_version')==2:data['setup_configs']=protocol['configs']
    data['chart_bounds']=json.loads((args.figure_dir/'summary.json').read_text())['chart_bounds']
    print('Saved:',write_page(data,args.output_dir,args.figure_dir))


if __name__=='__main__':main()
