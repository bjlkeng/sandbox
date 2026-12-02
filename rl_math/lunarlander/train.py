"""State-vector REINFORCE baseline, GAE actor-critic and PPO benchmark."""
import argparse
from dataclasses import asdict, dataclass, fields, replace
import json
import math
from pathlib import Path
import platform
from time import perf_counter
import gymnasium as gym
import numpy as np
import torch
from algorithms.ppo_batch import FrozenRollout, freeze_rollout, optimize_batch, diagnostics
from algorithms.neural_reinforce import step_loss
from algorithms.neural_value import value_loss
from common.networks import CategoricalMLPPolicy, ValueMLP
from common.returns import discounted_returns
from lunarlander.collection import VectorCollector
from lunarlander.evaluation import evaluate


@dataclass(frozen=True)
class Config:
    mode: str = 'ppo'
    seed: int = 0
    budget: int = 1024000
    device: str = 'cuda'
    num_envs: int = 16
    rollout_length: int = 128
    gamma: float = .99
    gae_lambda: float = .95
    actor_lr: float = .001
    critic_lr: float = .001
    critic_epochs: int = 4
    epochs: int = 4
    minibatch_size: int = 256
    clip_range: float = .2
    target_kl: float | None = .03
    max_grad_norm: float = .5
    advantage_normalization: bool = True
    entropy_coefficient: float = 0.
    eval_interval: int = 102400
    eval_episodes: int = 5
    evaluation_greedy: bool = False
    eval_cap: int = 1000
    threads: int = 1

    def validate(self):
        if self.mode not in ('baseline','gae','ppo') or self.device not in ('cpu','cuda'):
            raise ValueError('unknown mode/device')
        for name in ('budget','num_envs','rollout_length','critic_epochs','epochs','minibatch_size',
                     'eval_interval','eval_episodes','eval_cap','threads'):
            if type(getattr(self,name)) is not int or getattr(self,name) < 1:
                raise ValueError(name+' must be a positive integer')
        if type(self.seed) is not int or not 0 <= self.seed < 100:
            raise ValueError('seed must be an integer in [0,100) for disjoint seed ranges')
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError('gamma/lambda must be in [0,1]')
        for x in (self.actor_lr,self.critic_lr,self.max_grad_norm):
            if not math.isfinite(x) or x <= 0:
                raise ValueError('positive finite rates/gradient bound required')
        if not math.isfinite(self.clip_range) or not 0 < self.clip_range < 1:
            raise ValueError('clip_range must be in (0,1)')
        if self.target_kl is not None and (not math.isfinite(self.target_kl) or self.target_kl <= 0):
            raise ValueError('positive finite target_kl or None required')
        if not math.isfinite(self.entropy_coefficient) or self.entropy_coefficient < 0:
            raise ValueError('invalid entropy coefficient')
        if type(self.advantage_normalization) is not bool or type(self.evaluation_greedy) is not bool:
            raise ValueError('normalization/evaluation settings must be boolean')


@dataclass(frozen=True)
class ScheduledConfig(Config):
    """Opt-in schedule; old Config serialization stays byte-compatible."""
    actor_lr_schedule: str = 'linear'

    def validate(self):
        super().validate()
        if self.actor_lr_schedule not in ('constant','linear'):
            raise ValueError('actor_lr_schedule must be constant or linear')


def config_from_dict(values):
    cls=ScheduledConfig if 'actor_lr_schedule' in values else Config
    return cls(**values)


def actor_learning_rate(cfg, packet_start):
    """Set once per fresh packet, not per minibatch or evaluation.

    Linear decay is eta0*(1-packet_start/budget). The first packet uses eta0;
    the final partial packet retains a small positive rate. At the budget the
    schedule reaches zero, with no further packet to optimize.
    """
    if getattr(cfg,'actor_lr_schedule','constant')=='constant':return cfg.actor_lr
    return cfg.actor_lr*max(0.,1-packet_start/cfg.budget)


@torch.no_grad()
def freeze_packet(actor, critic, streams, cfg):
    """GAE is computed per stream, never across independent environments.

    This neural benchmark uses uniform transition actor weights for ALL methods,
    unlike the exact discounted-start-state probes and previous CartPole study.
    It is an approximate training convention, not their exact objective gradient.
    """
    streams = [s for s in streams if s]
    if not streams:
        raise ValueError('nonempty packet required')
    if cfg.mode == 'baseline':
        if any(s[0].t != 0 or not s[-1].terminated or any(x.truncated or x.terminated for x in s[:-1])
               or s[-1].truncated for s in streams):
            raise ValueError('MC requires complete true-terminal episodes under one policy')
        steps = [x for s in streams for x in s]
        ref = next(actor.parameters())
        obs = torch.tensor([x.observation for x in steps], device=ref.device, dtype=ref.dtype)
        actions = torch.tensor([x.action for x in steps], device=ref.device)
        old_all = actor.log_probabilities(obs)
        values = critic(obs)
        target = values.new_tensor([g for s in streams for g in discounted_returns([x.reward for x in s],cfg.gamma)])
        return FrozenRollout(obs,actions,old_all.gather(1,actions[:,None]).squeeze(1),old_all,
            values,target-values,target,torch.ones_like(values),
            torch.tensor([x.t for x in steps],device=ref.device),len(streams))
    packets = [freeze_rollout(actor,critic,s,gamma=cfg.gamma,lambda_=cfg.gae_lambda) for s in streams]
    combined = {f.name:torch.cat([getattr(b,f.name) for b in packets])
                for f in fields(FrozenRollout) if f.name != 'episode_segments'}
    combined['weights'] = torch.ones_like(combined['advantages'])
    return FrozenRollout(**combined,episode_segments=sum(b.episode_segments for b in packets))


def update(actor, critic, ao, co, batch, cfg, cycle):
    if cfg.mode == 'ppo':
        return optimize_batch(actor,critic,ao,co,batch,epochs=cfg.epochs,minibatch_size=cfg.minibatch_size,
            clip_range=cfg.clip_range,max_grad_norm=cfg.max_grad_norm,target_kl=cfg.target_kl,
            shuffle_seed=cfg.seed*100000+cycle,normalize_advantages=cfg.advantage_normalization,
            entropy_coefficient=cfg.entropy_coefficient)
    advantages = batch.advantages
    if cfg.advantage_normalization:
        advantages = (advantages-advantages.mean())/(advantages.std(correction=0)+1e-8)
    distribution = actor.distribution(batch.observations)
    loss = -(distribution.log_prob(batch.actions)*advantages).mean()
    loss -= cfg.entropy_coefficient*distribution.entropy().mean()
    am = step_loss(loss,actor.parameters(),ao,max_grad_norm=cfg.max_grad_norm)
    # Fit AFTER the actor has consumed pre-fit baselines/frozen GAE targets.
    for _ in range(cfg.critic_epochs):
        vm = step_loss(value_loss(critic(batch.observations),batch.targets),critic.parameters(),co,
                       max_grad_norm=cfg.max_grad_norm)
    return dict(diagnostics(actor,batch,cfg.clip_range),actor_updates=1,critic_updates=cfg.critic_epochs,
                early_stopped=False,actor_loss=am['loss'],value_loss=vm['loss'],
                gradient_norm=am['gradient_norm'],critic_gradient_norm=vm['gradient_norm'])


def write_json(path, value):
    """Atomic file replacement, but never reuse an existing run directory."""
    path = Path(path); temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def save_checkpoint(path, actor, critic, cfg, step):
    torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),config=asdict(cfg),
                    train_interactions=step),path)


def train(cfg, output_dir):
    cfg.validate()
    output = Path(output_dir); output.mkdir(parents=True,exist_ok=False)
    write_json(output/'config.json',asdict(cfg)); (output/'checkpoints').mkdir()
    torch.set_num_threads(cfg.threads); torch.manual_seed(cfg.seed)
    started, evaluation_seconds = perf_counter(), 0.
    actor = CategoricalMLPPolicy(8,4,device=cfg.device)
    critic = ValueMLP(8,device=cfg.device)
    ao = torch.optim.Adam(actor.parameters(),lr=cfg.actor_lr)
    co = torch.optim.Adam(critic.parameters(),lr=cfg.critic_lr)
    raw = dict(config=asdict(cfg),status='running',evaluations=[],updates=[],checkpoints=[],
        actor_updates=0,critic_updates=0,train_interactions=0,unupdated_transitions=0,
        architecture=dict(observation_size=8,action_size=4,hidden_sizes=[64,64],activation='tanh',dtype='float32'),
        conventions=dict(actor_weights='uniform transition mean, all methods; approximate neural benchmark',
            targets='MC G_t or per-stream GAE(lambda)+frozen V, discounted gamma',
            training='physical termination; no external TimeLimit; incomplete MC tails not fitted',
            evaluation='separate capped undiscounted stochastic returns; private per-episode NumPy RNG',
            continuation='fresh-policy packets may split continuing episodes for GAE/PPO'),
        versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
            gymnasium=gym.__version__,cuda=torch.version.cuda),
        device=str(next(actor.parameters()).device),gpu=torch.cuda.get_device_name() if cfg.device=='cuda' else None)
    collector = VectorCollector(actor,count=cfg.num_envs,seed=cfg.seed)
    collector.begin_packet(cfg.mode=='baseline')
    packet = [[] for _ in range(cfg.num_envs)]

    def evaluate_now():
        nonlocal evaluation_seconds
        before = perf_counter()
        item = evaluate(actor,[2000000000+cfg.seed*10000+i for i in range(cfg.eval_episodes)],
            action_seed=900000000+cfg.seed,greedy=cfg.evaluation_greedy,cap=cfg.eval_cap)
        evaluation_seconds += perf_counter()-before
        step = collector.interactions
        item.update(train_interactions=step,actor_updates=raw['actor_updates'],critic_updates=raw['critic_updates'],
                    cycles=len(raw['updates']),elapsed_seconds=perf_counter()-started)
        raw['evaluations'].append(item)
        relative = f'checkpoints/step{step:08d}.pt'
        save_checkpoint(output/relative,actor,critic,cfg,step)
        raw['checkpoints'].append(dict(train_interactions=step,path=relative))
        raw['train_interactions']=step
        write_json(output/'metrics.json',raw)
        print(f'{cfg.mode} seed{cfg.seed} {cfg.device} {step}/{cfg.budget} return={item["mean_return"]:.1f} '
              f'landed={item["rates"]["landed"]:.0%} elapsed={perf_counter()-started:.1f}s',flush=True)

    try:
        evaluate_now()
        while collector.interactions < cfg.budget:
            packet_size = sum(map(len,packet))
            to_eval = cfg.eval_interval-collector.interactions%cfg.eval_interval
            count = min(to_eval,cfg.budget-collector.interactions)
            if cfg.mode != 'baseline':
                count = min(count,cfg.rollout_length*cfg.num_envs-packet_size)
            collected = collector.collect(count)
            for dest, source in zip(packet,collected):
                dest.extend(source)
            at_end = collector.interactions == cfg.budget
            ready = collector.packet_complete if cfg.mode=='baseline' else sum(map(len,packet))==cfg.rollout_length*cfg.num_envs
            if ready or (at_end and cfg.mode!='baseline'):
                batch = freeze_packet(actor,critic,packet,cfg)
                packet_start=collector.interactions-len(batch.actions)
                rate=actor_learning_rate(cfg,packet_start)
                for group in ao.param_groups:group['lr']=rate
                result = update(actor,critic,ao,co,batch,cfg,len(raw['updates']))
                # Keep aggregates; per-minibatch diagnostics can be numerous.
                minis = result.pop('minibatches',[])
                if minis:
                    for key in ('actor_loss','value_loss','gradient_norm','critic_gradient_norm'):
                        result[key]=float(np.mean([m[key] for m in minis]))
                result.update(train_interactions=collector.interactions,transitions=len(batch.actions),
                              episode_segments=batch.episode_segments,actor_lr=rate,packet_start=packet_start)
                raw['updates'].append(result)
                raw['actor_updates']+=result['actor_updates']; raw['critic_updates']+=result['critic_updates']
                packet = [[] for _ in range(cfg.num_envs)]
                if not at_end:
                    collector.begin_packet(cfg.mode=='baseline')
            if collector.interactions%cfg.eval_interval==0 or at_end:
                evaluate_now()
        raw.update(status='complete',train_interactions=collector.interactions,
                   unupdated_transitions=sum(map(len,packet)),training_episodes=collector.finished_episodes,
                   evaluation_interactions=sum(x['interactions'] for x in raw['evaluations']))
        # Pending incomplete MC episodes remain data, never fake terminal returns.
        write_json(output/'pending.json',[[asdict(s) for s in stream] for stream in packet])
    except BaseException as error:
        raw.update(status='failed',failure=repr(error),train_interactions=collector.interactions,
                   unupdated_transitions=sum(map(len,packet)))
        write_json(output/'pending.json',[[asdict(s) for s in stream] for stream in packet])
        raise
    finally:
        collector.close()
        raw['runtime_seconds']=dict(total=perf_counter()-started,evaluation=evaluation_seconds)
        write_json(output/'metrics.json',raw)
    return raw


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--mode',choices=('baseline','gae','ppo'))
    for name,kind in (('seed',int),('budget',int),('device',str),('actor-lr',float),('eval-interval',int),('eval-episodes',int)):
        parser.add_argument('--'+name,type=kind)
    args=parser.parse_args(argv)
    cfg=config_from_dict(json.loads(args.config.read_text())) if args.config else Config()
    overrides={k:getattr(args,k) for k in ('mode','seed','budget','device','actor_lr','eval_interval','eval_episodes')
               if getattr(args,k) is not None}
    train(replace(cfg,**overrides),args.output_dir)


if __name__=='__main__':
    main()
