"""One reproducible PPO collect/GAE/minibatch cycle runner, with separate evaluation."""
import argparse
from dataclasses import asdict,dataclass,replace
import json
import math
from pathlib import Path
import platform
from time import perf_counter
import gymnasium as gym
import numpy as np
import torch
from algorithms.ppo_batch import freeze_rollout,optimize_batch
from cartpole.evaluation import evaluate
from cartpole.rollouts import Collector
from cartpole.train import save_checkpoint
from common.networks import CategoricalMLPPolicy,ValueMLP


@dataclass(frozen=True)
class PPOConfig:
    mode:str='ppo'
    seed:int=0
    budget:int=10000
    device:str='cuda'
    gamma:float=.99
    gae_lambda:float=.95
    actor_lr:float=.0003
    critic_lr:float=.003
    rollout_length:int=256
    epochs:int=4
    minibatch_size:int=64
    clip_range:float=.2
    target_kl:float|None=.03
    max_grad_norm:float=10.
    advantage_normalization:bool=False
    entropy_coefficient:float=0.
    eval_interval:int=5000
    eval_episodes:int=5
    evaluation_greedy:bool=False
    threads:int=1

    def validate(self):
        if self.mode!='ppo' or self.device not in ('cpu','cuda'):
            raise ValueError('PPO mode and cpu/cuda device required')
        for name in ('budget','rollout_length','epochs','minibatch_size','eval_interval','eval_episodes','threads'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:raise ValueError(name+' must be positive integer')
        if type(self.seed) is not int or self.seed<0:raise ValueError('nonnegative integer seed required')
        if not 0<=self.gamma<=1 or not 0<=self.gae_lambda<=1:raise ValueError('gamma/lambda in[0,1] required')
        if not math.isfinite(self.clip_range) or not 0<self.clip_range<1:raise ValueError('clip_range in(0,1) required')
        for x in (self.actor_lr,self.critic_lr,self.max_grad_norm):
            if not math.isfinite(x) or x<=0:raise ValueError('positive finite rates/gradient bound required')
        if self.target_kl is not None and (not math.isfinite(self.target_kl) or self.target_kl<=0):raise ValueError('positive KL target or None required')
        if not math.isfinite(self.entropy_coefficient) or self.entropy_coefficient<0:raise ValueError('nonnegative entropy coefficient required')
        if type(self.advantage_normalization) is not bool or type(self.evaluation_greedy) is not bool:raise ValueError('boolean normalization/evaluation settings required')


def train(cfg,output_dir):
    cfg.validate();output=Path(output_dir);output.mkdir(parents=True,exist_ok=False)
    (output/'config.json').write_text(json.dumps(asdict(cfg),indent=2)+'\n')
    (output/'checkpoints').mkdir()
    torch.set_num_threads(cfg.threads);torch.manual_seed(cfg.seed)
    started=perf_counter();eval_seconds=0.
    actor=CategoricalMLPPolicy(4,2,device=cfg.device);critic=ValueMLP(4,device=cfg.device)
    ao=torch.optim.Adam(actor.parameters(),lr=cfg.actor_lr);co=torch.optim.Adam(critic.parameters(),lr=cfg.critic_lr)
    raw=dict(config=asdict(cfg),updates=[],evaluations=[],checkpoints=[],actor_updates=0,critic_updates=0,
        architecture=dict(observation_size=4,action_size=2,hidden_sizes=[64,64],activation='tanh',dtype='float32'),
        objective=dict(training='discounted return to physical termination; no external TimeLimit',
          actor_weights='sum gamma**original_episode_t / represented episode segments; minibatch means scaled N/E',
          approximation='policies may change between rollout packets within an episode',evaluation='separate capped500 return'),
        versions=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
                      cuda=torch.version.cuda,gymnasium=gym.__version__),
        device=str(next(actor.parameters()).device),gpu=torch.cuda.get_device_name() if cfg.device=='cuda' else None)
    def evaluate_now(step):
        nonlocal eval_seconds
        t=perf_counter();seeds=[2000000000+cfg.seed*10000+i for i in range(cfg.eval_episodes)]
        item=evaluate(actor,seeds,action_seed=900000000+cfg.seed,greedy=cfg.evaluation_greedy)
        item.update(train_interactions=step,mean_return=float(np.mean(item['returns'])),actor_updates=raw['actor_updates'],cycles=len(raw['updates']))
        eval_seconds+=perf_counter()-t;raw['evaluations'].append(item)
        relative=f'checkpoints/step{step:08d}.pt';save_checkpoint(output/relative,actor,critic,cfg,step)
        raw['checkpoints'].append(dict(train_interactions=step,path=relative,actor_updates=raw['actor_updates'],cycles=len(raw['updates'])))
        (output/'metrics.json').write_text(json.dumps(raw,indent=2,allow_nan=False)+'\n')
        print(f'ppo seed{cfg.seed} train={step}/{cfg.budget} eval={item["mean_return"]:.1f}',flush=True)
    save_checkpoint(output/'initial.pt',actor,critic,cfg,0);evaluate_now(0)
    last=[]
    with gym.make('CartPole-v1',max_episode_steps=-1) as env:
        collector=Collector(env,actor,seed_base=cfg.seed*10000000+100000,action_seed=cfg.seed*10000000+200000)
        while collector.interactions<cfg.budget:
            count=min(cfg.rollout_length,cfg.budget-collector.interactions,cfg.eval_interval-collector.interactions%cfg.eval_interval)
            last=collector.collect_steps(count)
            packet=freeze_rollout(actor,critic,last,gamma=cfg.gamma,lambda_=cfg.gae_lambda)
            result=optimize_batch(actor,critic,ao,co,packet,epochs=cfg.epochs,minibatch_size=cfg.minibatch_size,
                clip_range=cfg.clip_range,max_grad_norm=cfg.max_grad_norm,target_kl=cfg.target_kl,
                shuffle_seed=cfg.seed*100000+len(raw['updates']),normalize_advantages=cfg.advantage_normalization,
                entropy_coefficient=cfg.entropy_coefficient)
            result.update(train_interactions=collector.interactions,collected_transitions=len(last),
                          episode_segments=packet.episode_segments,first_episode_id=last[0].episode_id,last_episode_id=last[-1].episode_id,
                          start_t=last[0].t,end_t=last[-1].t,gradient_norm=float(np.mean([m['gradient_norm'] for m in result['minibatches']])) if result['minibatches'] else 0.)
            raw['updates'].append(result);raw['actor_updates']+=result['actor_updates'];raw['critic_updates']+=result['critic_updates']
            if collector.interactions%cfg.eval_interval==0:evaluate_now(collector.interactions)
        raw['train_interactions']=collector.interactions
        raw['training_reset_seeds']=list(range(collector.seed_base,collector.seed_base+collector.episode_id+1))
        raw['continuation']=dict(observation=collector.observation,episode_t=collector.t,episode_id=collector.episode_id)
    if raw['evaluations'][-1]['train_interactions']!=cfg.budget:evaluate_now(cfg.budget)
    raw['evaluation_interactions']=sum(e['interactions'] for e in raw['evaluations'])
    raw['unupdated_transitions']=0
    raw['runtime_seconds']=dict(total=perf_counter()-started,evaluation=eval_seconds)
    save_checkpoint(output/'final.pt',actor,critic,cfg,cfg.budget)
    from dataclasses import asdict as step_dict
    (output/'pending.json').write_text(json.dumps(dict(last_updated_rollout=[step_dict(s) for s in last]),indent=2)+'\n')
    (output/'metrics.json').write_text(json.dumps(raw,indent=2,allow_nan=False)+'\n')
    return raw


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run');run.add_argument('--config',type=Path);run.add_argument('--output-dir',type=Path,required=True)
    for name,kind in (('seed',int),('budget',int),('device',str),('actor-lr',float),('eval-interval',int),('eval-episodes',int)):
        run.add_argument('--'+name,type=kind)
    show=sub.add_parser('show');show.add_argument('root',type=Path)
    args=parser.parse_args(argv)
    if args.command=='show':
        raw=json.loads((args.root/'metrics.json').read_text());print(json.dumps({k:raw[k] for k in ('config','train_interactions','actor_updates','runtime_seconds')},indent=2));return
    cfg=PPOConfig(**json.loads(args.config.read_text())) if args.config else PPOConfig()
    overrides={k:getattr(args,k) for k in ('seed','budget','device','actor_lr','eval_interval','eval_episodes') if getattr(args,k) is not None}
    train(replace(cfg,**overrides),args.output_dir)

if __name__=='__main__':main()
