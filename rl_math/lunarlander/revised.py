"""Frozen joint setup requested after the original five-seed study."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
from lunarlander.train import Config,ScheduledConfig,train,write_json


def configs():
    return dict(
        baseline=Config(mode='baseline',gamma=.999,num_envs=4),
        gae=Config(mode='gae',gamma=.999,gae_lambda=.98),
        ppo=ScheduledConfig(mode='ppo',gamma=.999,gae_lambda=.98,rollout_length=1024,
            minibatch_size=64,entropy_coefficient=.01,actor_lr=.0003))


def pilot(output):
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    candidates={m:replace(c,seed=91,budget=65536,eval_interval=32768) for m,c in configs().items()}
    write_json(root/'plan.json',dict(purpose='Numerical/runtime smoke of requested settings; no score-based selection',
        configs={m:asdict(c) for m,c in candidates.items()}))
    results=[]
    for mode,cfg in candidates.items():
        raw=train(cfg,root/mode)
        results.append(dict(mode=mode,status=raw['status'],runtime_seconds=raw['runtime_seconds'],
            train_interactions=raw['train_interactions'],evaluation_interactions=raw['evaluation_interactions'],
            actor_updates=raw['actor_updates'],critic_updates=raw['critic_updates'],
            unupdated_transitions=raw['unupdated_transitions'],evaluations=raw['evaluations']))
        write_json(root/'summary.json',results)
    return results


def freeze(pilot_root,output):
    pilot_root=Path(pilot_root)
    results=json.loads((pilot_root/'summary.json').read_text())
    if len(results)!=3 or any(r['status']!='complete' for r in results):
        raise ValueError('all three declared smoke runs must complete before final jobs')
    protocol=dict(schema_version=2,label='Revised joint setup: recommendations2/3/4',
        methods=list(configs()),seeds=list(range(5)),configs={m:asdict(c) for m,c in configs().items()},
        stages=list(range(0,1024001,102400)),workers=3,pilots=results,
        changes=dict(all_methods='gamma .99 -> .999',baseline='16 -> 4 complete episodes/packet',
            gae='lambda .95 -> .98; original16x128 packet and actor.001 preserved',
            ppo='lambda .98;16x1024 packet; minibatch64; entropy.01; actor.0003 linearly decays to0'),
        schedule='eta0*(1-packet_start/budget), constant within packet; last partial packet remains positive',
        objective='Uniform transition actor means, advantage normalization on, discounted MC/GAE targets; approximate neural benchmark',
        evaluation='Same five fixed stochastic episodes/seed/stage, cap1000, reset/action RNGs and eleven checkpoints as original',
        selection='First two evaluation episodes of every method, seed and stage; no score-based selection',
        scope='Combined setup intervention, not an isolated ablation. GAE update frequency, critic rates/steps, network, rewards and evaluation remain unchanged. No SB3 baseline or optional clipping ablation.',
        limits='Five training seeds, five evaluation episodes/stage; mean±sample seed SD is not a confidence interval. Same seed labels do not mean identical training trajectories across changed setups. All outcomes retained; no post-result retuning.')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(protocol,f,indent=2,allow_nan=False);f.write('\n')
    return protocol


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('pilot');p.add_argument('--output-dir',type=Path,required=True)
    f=sub.add_parser('freeze');f.add_argument('root',type=Path);f.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if a.command=='pilot':pilot(a.output_dir)
    else:freeze(a.root,a.output)


if __name__=='__main__':main()
