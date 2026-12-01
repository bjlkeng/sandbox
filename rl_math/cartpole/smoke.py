"""Small neural REINFORCE collection/update/evaluation smoke, not a benchmark."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter
import gymnasium as gym
import torch
from algorithms.neural_reinforce import reinforce_loss,step_loss
from common.networks import CategoricalMLPPolicy,ValueMLP
from algorithms.neural_value import value_loss
from common.returns import discounted_returns
from cartpole.rollouts import Collector
from cartpole.evaluation import evaluate

def run_smoke(*,device='cuda',seed=7,updates=3,mode='full_return'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    policy=CategoricalMLPPolicy(4,2,device=device)
    optimizer=torch.optim.Adam(policy.parameters(),lr=.003)
    critic=ValueMLP(4,device=device)
    critic_optimizer=torch.optim.Adam(critic.parameters(),lr=.003)
    before=evaluate(policy,[100000+seed,100001+seed])
    started=perf_counter();metrics=[]
    # The training objective is discounted return to PHYSICAL task termination.
    # Disable the external 500-step wrapper so plain MC never invents its tail.
    with gym.make('CartPole-v1',max_episode_steps=-1) as env:
        collector=Collector(env,policy,seed_base=seed,action_seed=seed+50000)
        for _ in range(updates):
            episodes,tail=collector.collect_episodes(4)
            assert not tail and all(e[-1].terminated for e in episodes)
            logps=[];rewards=[]
            for episode in episodes:
                obs=torch.tensor([s.observation for s in episode])
                actions=torch.tensor([s.action for s in episode],device=device)
                logps.append(policy.distribution(obs).log_prob(actions))
                rewards.append([s.reward for s in episode])
            # Freeze predictions before measuring the actor; fit this batch only afterward.
            observations=torch.tensor([s.observation for e in episodes for s in e])
            baselines=None
            if mode=="baseline":
                with torch.no_grad():
                    predictions=critic(observations)
                baselines=list(predictions.split([len(e) for e in episodes]))
            loss=reinforce_loss(logps,rewards,.99,mode="reward_to_go" if mode=="baseline" else mode,
                                baselines=baselines)
            metric=step_loss(loss,policy.parameters(),optimizer,max_grad_norm=10.)
            if mode=="baseline":
                targets=[g for r in rewards for g in discounted_returns(r,.99)]
                for _ in range(5):
                    value_metric=step_loss(value_loss(critic(observations),targets),critic.parameters(),critic_optimizer,
                                           max_grad_norm=10.)
                metric['value_loss']=value_metric['loss']
                metric['baseline_mean']=predictions.mean().item()
            metric['train_interactions']=collector.interactions;metrics.append(metric)
        interactions=collector.interactions
    return {'config':{'mode':mode,'seed':seed,'device':device,'updates':updates,'gamma':.99,'lr':.003,'batch_episodes':4,
                      'training_time_limit':None,'evaluation_time_limit':500,'max_grad_norm':10.},
            'updates':metrics,'before':before,'after':evaluate(policy,[100000+seed,100001+seed]),
            'train_interactions':interactions,'seconds':perf_counter()-started,
            'versions':{'python':platform.python_version(),'torch':torch.__version__,'gymnasium':gym.__version__}}

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--updates',type=int,default=3)
    parser.add_argument('--mode',choices=('full_return','reward_to_go','baseline'),default='full_return')
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.output_dir.exists():parser.error('choose a new output directory')
    raw=run_smoke(device=args.device,seed=args.seed,updates=args.updates,mode=args.mode)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    (args.output_dir/'smoke.json').write_text(json.dumps(raw,indent=2,allow_nan=False)+'\n')
    print(f'{raw["train_interactions"]} training steps; separate eval before/after {raw["before"]["returns"]}/{raw["after"]["returns"]}; {raw["seconds"]:.3f}s')

if __name__=='__main__':main()
