"""One seeded CartPole run; explicit updates and separate capped evaluation.

python -m cartpole.train run --mode baseline --budget 1000 --device cpu --output-dir runs/train-smoke
python -m cartpole.train run --config runs/train-smoke/config.json --output-dir runs/train-replay
python -m cartpole.train show runs/train-smoke
"""

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch

from algorithms.neural_reinforce import reinforce_loss, step_loss
from algorithms.neural_value import value_loss
from algorithms.neural_actor_critic import actor_critic_losses
from common.networks import CategoricalMLPPolicy, ValueMLP
from common.returns import discounted_returns
from cartpole.evaluation import evaluate
from cartpole.rollouts import Collector


MODES=('full_return','reward_to_go','baseline','td','n_step','gae')


@dataclass(frozen=True)
class TrainConfig:
    mode: str = 'baseline'
    seed: int = 0
    budget: int = 1000
    device: str = 'cuda'
    gamma: float = .99
    actor_lr: float = .003
    critic_lr: float = .003
    episodes_per_batch: int = 8
    critic_epochs: int = 5
    max_grad_norm: float = 10.
    eval_interval: int = 10000
    eval_episodes: int = 5
    evaluation_greedy: bool = False
    threads: int = 1
    rollout_length: int = 32
    n_steps: int = 5
    gae_lambda: float = .95
    advantage_normalization: bool = False
    entropy_coefficient: float = 0.

    def validate(self):
        if self.mode not in MODES or self.device not in ('cpu','cuda'):
            raise ValueError('unknown mode/device')
        for name in ('budget','episodes_per_batch','critic_epochs','eval_interval','eval_episodes','threads','rollout_length','n_steps'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:raise ValueError(name+' must be positive integer')
        if type(self.seed) is not int or self.seed<0:raise ValueError('seed must be nonnegative integer')
        if not 0<=self.gamma<=1:raise ValueError('gamma must be in[0,1]')
        if not 0<=self.gae_lambda<=1:raise ValueError('lambda must be in[0,1]')
        if type(self.advantage_normalization) is not bool:raise ValueError('normalization must be boolean')
        if not math.isfinite(self.entropy_coefficient) or self.entropy_coefficient<0:raise ValueError('invalid entropy coefficient')
        if self.mode in ('full_return','reward_to_go','baseline') and (self.advantage_normalization or self.entropy_coefficient):
            raise ValueError('MC comparison keeps normalization/entropy disabled')
        for x in (self.actor_lr,self.critic_lr,self.max_grad_norm):
            if not math.isfinite(x) or x<=0:raise ValueError('rates/clip must be positive finite')


def mc_update(actor,critic,actor_optimizer,critic_optimizer,episodes,cfg):
    """Actor uses prefit predictions; only then regress the critic to G_t."""
    if any(not e or e[0].t!=0 or not e[-1].terminated or any(s.terminated or s.truncated for s in e[:-1])
           for e in episodes):
        raise ValueError('MC updates require complete true-terminal episodes from t0')
    logps,rewards=[],[]
    observations=torch.tensor([s.observation for e in episodes for s in e])
    for episode in episodes:
        obs=torch.tensor([s.observation for s in episode])
        actions=torch.tensor([s.action for s in episode],device=cfg.device)
        logps.append(actor.distribution(obs).log_prob(actions));rewards.append([s.reward for s in episode])
    baseline=None
    if cfg.mode=='baseline':
        with torch.no_grad():predictions=critic(observations)
        baseline=list(predictions.split([len(e) for e in episodes]))
    loss=reinforce_loss(logps,rewards,cfg.gamma,mode='reward_to_go' if cfg.mode=='baseline' else cfg.mode,
                        baselines=baseline)
    metrics=step_loss(loss,actor.parameters(),actor_optimizer,max_grad_norm=cfg.max_grad_norm)
    metrics['critic_updates']=0
    if cfg.mode=='baseline':
        targets=[g for r in rewards for g in discounted_returns(r,cfg.gamma)]
        for _ in range(cfg.critic_epochs):
            vm=step_loss(value_loss(critic(observations),targets),critic.parameters(),critic_optimizer,
                         max_grad_norm=cfg.max_grad_norm)
        metrics['value_loss']=vm['loss'];metrics['critic_updates']=cfg.critic_epochs
    metrics['episode_lengths']=[len(e) for e in episodes]
    return metrics


def ac_update(actor,critic,ao,co,steps,cfg):
    observations=torch.tensor([s.observation for s in steps])
    successors=torch.tensor([s.next_observation for s in steps])
    actions=torch.tensor([s.action for s in steps],device=cfg.device)
    values=critic(observations)
    with torch.no_grad():next_values=critic(successors)
    distribution=actor.distribution(observations)
    actor_loss,critic_loss,advantage,target=actor_critic_losses(
        distribution.log_prob(actions),[s.reward for s in steps],values,next_values,
        [s.terminated for s in steps],[s.truncated for s in steps],[s.t for s in steps],cfg.gamma,
        episode_count=len({s.episode_id for s in steps}),n=cfg.n_steps if cfg.mode=="n_step" else 1,
        lambda_=cfg.gae_lambda if cfg.mode=='gae' else None,normalize_advantages=cfg.advantage_normalization,
        entropy=distribution.entropy(),entropy_coefficient=cfg.entropy_coefficient)
    result=step_loss(actor_loss,actor.parameters(),ao,max_grad_norm=cfg.max_grad_norm)
    vm=step_loss(critic_loss,critic.parameters(),co,max_grad_norm=cfg.max_grad_norm)
    for _ in range(1,cfg.critic_epochs):
        vm=step_loss(value_loss(critic(observations),target),critic.parameters(),co,max_grad_norm=cfg.max_grad_norm)
    result.update(value_loss=vm['loss'],critic_updates=cfg.critic_epochs,rollout_length=len(steps),
                  start_t=steps[0].t,end_t=steps[-1].t,mean_advantage=advantage.mean().item(),target_mean=target.mean().item(),policy_entropy=distribution.entropy().detach().mean().item())
    return result


def save_checkpoint(path,actor,critic,cfg,step):
    torch.save({'actor':{k:v.detach().cpu() for k,v in actor.state_dict().items()},
                'critic':{k:v.detach().cpu() for k,v in critic.state_dict().items()},
                'config':asdict(cfg),'train_interactions':step},path)


def train(cfg,output_dir,*,save_evaluation_checkpoints=False):
    cfg.validate();output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=False)
    (output_dir/'config.json').write_text(json.dumps(asdict(cfg),indent=2)+'\n')
    if save_evaluation_checkpoints:(output_dir/'checkpoints').mkdir()
    torch.set_num_threads(cfg.threads);torch.manual_seed(cfg.seed)
    started=perf_counter()
    actor=CategoricalMLPPolicy(4,2,device=cfg.device)
    critic=ValueMLP(4,device=cfg.device)
    ao=torch.optim.Adam(actor.parameters(),lr=cfg.actor_lr)
    co=torch.optim.Adam(critic.parameters(),lr=cfg.critic_lr)
    raw={'config':asdict(cfg),'updates':[],'evaluations':[],
         'architecture':{'observation_size':4,'action_size':2,'hidden_sizes':[64,64],'activation':'tanh','dtype':'float32'},
         'objective':{'training':'discounted return to physical termination; no external TimeLimit',
                      'actor_weights':'outer gamma**original_episode_t; mean of complete episode sums',
                      'evaluation':'separate stochastic/greedy undiscounted return capped at500'},
         'versions':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
                     'cuda':torch.version.cuda,'gymnasium':gym.__version__},
         'device':str(next(actor.parameters()).device),
         'gpu':torch.cuda.get_device_name() if cfg.device=='cuda' else None}
    raw['checkpoints']=[]
    raw['checkpoint_policy']='every evaluation' if save_evaluation_checkpoints else 'initial/final only'
    evaluation_seconds=0.
    def evaluate_now(step):
        nonlocal evaluation_seconds
        start=perf_counter()
        seeds=[2000000000+cfg.seed*10000+i for i in range(cfg.eval_episodes)]
        item=evaluate(actor,seeds,action_seed=900000000+cfg.seed,greedy=cfg.evaluation_greedy)
        item['train_interactions']=step;item['mean_return']=float(np.mean(item['returns']))
        raw['evaluations'].append(item);evaluation_seconds+=perf_counter()-start
        if save_evaluation_checkpoints:
            relative=f'checkpoints/step{step:08d}.pt'
            save_checkpoint(output_dir/relative,actor,critic,cfg,step)
            raw['checkpoints'].append(dict(train_interactions=step,path=relative,
                actor_updates=len(raw['updates']),cycles=len(raw['updates'])))
        raw['runtime_seconds']={'total':perf_counter()-started,'evaluation':evaluation_seconds}
        (output_dir/'metrics.json').write_text(json.dumps(raw,indent=2,allow_nan=False)+'\n')
        print(f'{cfg.mode} seed{cfg.seed} train={step}/{cfg.budget} eval={item["mean_return"]:.1f}',flush=True)
    save_checkpoint(output_dir/'initial.pt',actor,critic,cfg,0)
    evaluate_now(0)
    batch,tail,last_rollout=[],[],[]
    if cfg.mode in ('td','n_step','gae'):
        raw['objective']['actor_weights']='sum gamma**original_episode_t per one-episode segment; policy may change between segments'

    with gym.make('CartPole-v1',max_episode_steps=-1) as env:
        collector=Collector(env,actor,seed_base=cfg.seed*10000000+100000,
                            action_seed=cfg.seed*10000000+200000)
        while collector.interactions<cfg.budget:
            if cfg.mode in ('td','n_step','gae'):
                count=min(cfg.rollout_length,cfg.budget-collector.interactions,
                          cfg.eval_interval-collector.interactions%cfg.eval_interval)
                last_rollout=collector.collect_steps(count,stop_at_boundary=True)
                item=ac_update(actor,critic,ao,co,last_rollout,cfg)
                item['train_interactions']=collector.interactions;raw['updates'].append(item)
            else:
                step,=collector.collect_steps(1);tail.append(step)
                if step.terminated or step.truncated:
                    batch.append(tail);tail=[]
                    if len(batch)==cfg.episodes_per_batch:
                        item=mc_update(actor,critic,ao,co,batch,cfg)
                        item['train_interactions']=collector.interactions;raw['updates'].append(item);batch=[]
            if collector.interactions%cfg.eval_interval==0:evaluate_now(collector.interactions)
        raw['continuation']={'observation':collector.observation,'episode_t':collector.t,'episode_id':collector.episode_id}
        raw['train_interactions']=collector.interactions
        raw['training_reset_seeds']=list(range(collector.seed_base,collector.seed_base+collector.episode_id+1))
    # Budget tails stay raw. Never call an incomplete reward sum a complete MC return.
    pending={'complete_episodes':[[asdict(s) for s in e] for e in batch],
             'unfinished_episode':[asdict(s) for s in tail],
             'last_updated_rollout':[asdict(s) for s in last_rollout]}
    (output_dir/'pending.json').write_text(json.dumps(pending,indent=2)+'\n')
    raw['unupdated_transitions']=sum(map(len,batch))+len(tail)
    raw['actor_updates']=len(raw['updates'])
    raw['critic_updates']=sum(m['critic_updates'] for m in raw['updates'])
    if raw['evaluations'][-1]['train_interactions']!=cfg.budget:evaluate_now(cfg.budget)
    raw['evaluation_interactions']=sum(e['interactions'] for e in raw['evaluations'])
    save_checkpoint(output_dir/'final.pt',actor,critic,cfg,cfg.budget)
    raw['runtime_seconds']={'total':perf_counter()-started,'evaluation':evaluation_seconds}
    (output_dir/'metrics.json').write_text(json.dumps(raw,indent=2,allow_nan=False)+'\n')
    return raw


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    run=commands.add_parser('run')
    run.add_argument('--config',type=Path)
    run.add_argument('--output-dir',type=Path,required=True)
    run.add_argument('--save-evaluation-checkpoints',action='store_true')
    for name,kind in (('mode',str),('seed',int),('budget',int),('device',str),('eval-interval',int),('eval-episodes',int)):
        run.add_argument('--'+name,type=kind)
    show=commands.add_parser('show');show.add_argument('path',type=Path)
    args=parser.parse_args(argv)
    if args.command=='show':
        raw=json.loads((args.path/'metrics.json').read_text())
        print(json.dumps({k:raw[k] for k in ('config','train_interactions','actor_updates','evaluation_interactions','runtime_seconds')},indent=2))
        print('Final capped evaluation:',raw['evaluations'][-1]['returns']);return
    cfg=TrainConfig(**json.loads(args.config.read_text())) if args.config else TrainConfig()
    overrides={k:getattr(args,k) for k in ('mode','seed','budget','device','eval_interval','eval_episodes') if getattr(args,k) is not None}
    train(replace(cfg,**overrides),args.output_dir,save_evaluation_checkpoints=args.save_evaluation_checkpoints)

if __name__=='__main__':main()
