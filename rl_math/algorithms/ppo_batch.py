"""Frozen rollout snapshots and explicit PPO minibatch/epoch optimization."""
from dataclasses import dataclass
import math
import torch
from algorithms.advantages import gae_advantages
from algorithms.neural_reinforce import step_loss
from algorithms.neural_value import value_loss
from algorithms.ppo import ppo_clip_loss


@dataclass(frozen=True)
class FrozenRollout:
    """Owned detached tensor copies. Treat their contents as read-only."""
    observations: torch.Tensor
    actions: torch.Tensor
    old_logp: torch.Tensor
    old_log_all: torch.Tensor
    old_values: torch.Tensor
    advantages: torch.Tensor
    targets: torch.Tensor
    weights: torch.Tensor
    original_times: torch.Tensor
    episode_segments: int


@torch.no_grad()
def freeze_rollout(actor, critic, steps, *, gamma=.99, lambda_=.95):
    """Call immediately after collection, BEFORE changing actor or critic.

    Preserve the gridworld/CartPole termination/truncation bootstrap rules.
    Count each episode represented in this packet once; a continuing episode
    can span policy updates, so this is an approximate training surrogate.
    """
    if not steps:
        raise ValueError('a nonempty consecutive rollout is required')
    reference=next(actor.parameters()); other=next(critic.parameters())
    if reference.device!=other.device or reference.dtype!=other.dtype:
        raise ValueError('actor and critic must share dtype/device')
    observations=torch.tensor([s.observation for s in steps],device=reference.device,dtype=reference.dtype)
    successors=torch.tensor([s.next_observation for s in steps],device=reference.device,dtype=reference.dtype)
    actions=torch.tensor([s.action for s in steps],device=reference.device)
    times=torch.tensor([s.t for s in steps],device=reference.device)
    old_all=actor.log_probabilities(observations)
    old_logp=old_all.gather(1,actions[:,None]).squeeze(1)
    values=critic(observations)
    advantage=gae_advantages([s.reward for s in steps],values,critic(successors),
        [s.terminated for s in steps],[s.truncated for s in steps],gamma,lambda_=lambda_)
    targets=advantage+values
    count=len({s.episode_id for s in steps})
    # Scaling a minibatch mean this way estimates the same full-packet sum/E.
    weights=values.new_tensor(gamma).pow(times)*len(steps)/count
    snapshot=lambda x:x.detach().clone()
    return FrozenRollout(*(snapshot(x) for x in (observations,actions,old_logp,old_all,
                          values,advantage,targets,weights,times)),count)


@torch.no_grad()
def diagnostics(actor,batch,clip_range):
    log_all=actor.log_probabilities(batch.observations)
    logp=log_all.gather(1,batch.actions[:,None]).squeeze(1)
    difference=logp-batch.old_logp
    ratio=difference.exp()
    # Nonnegative sample estimator of KL(old||new), not a hard constraint.
    approximate_kl=((ratio-1)-difference).mean()
    exact_kl=(batch.old_log_all.exp()*(batch.old_log_all-log_all)).sum(-1).mean()
    entropy=-(log_all.exp()*log_all).sum(-1).mean()
    return dict(approx_kl=approximate_kl.item(),exact_kl=max(0.,exact_kl.item()),
                clip_fraction=((ratio-1).abs()>clip_range).float().mean().item(),entropy=entropy.item())


def optimize_batch(actor,critic,actor_optimizer,critic_optimizer,batch,*,epochs=4,
                   minibatch_size=64,clip_range=.2,max_grad_norm=10.,target_kl=.03,
                   shuffle_seed=0,normalize_advantages=False,entropy_coefficient=0.):
    """Reuse ONE fixed packet, then the caller must collect fresh data.

    Before each minibatch, stop all further updates if full-batch approximate
    KL exceeds target_kl. One step can overshoot; this is no hard KL guarantee.
    Entropy and normalization are explicit optional actor changes (default off).
    Critic regression uses fixed A+V targets and ordinary MSE, without a half.
    """
    if type(epochs) is not int or epochs<1 or type(minibatch_size) is not int or minibatch_size<1:
        raise ValueError('positive integer epochs/minibatch size required')
    if not math.isfinite(clip_range) or not 0<clip_range<1:
        raise ValueError('clip_range must be in (0,1)')
    if target_kl is not None and (not math.isfinite(target_kl) or target_kl<=0):
        raise ValueError('positive finite target_kl or None required')
    if not math.isfinite(entropy_coefficient) or entropy_coefficient<0:
        raise ValueError('nonnegative finite entropy coefficient required')
    generator=torch.Generator(device='cpu').manual_seed(shuffle_seed)
    advantage=batch.advantages
    if normalize_advantages:
        advantage=(advantage-advantage.mean())/(advantage.std(correction=0)+1e-8)
    history=[];stopped=False;epochs_started=0
    for epoch in range(epochs):
        epochs_started+=1
        permutation=torch.randperm(len(advantage),generator=generator)
        for indices in permutation.split(minibatch_size):
            before=diagnostics(actor,batch,clip_range)
            if target_kl is not None and before['approx_kl']>target_kl:
                stopped=True;break
            indices=indices.to(batch.actions.device)
            distribution=actor.distribution(batch.observations[indices])
            actor_loss=ppo_clip_loss(distribution.log_prob(batch.actions[indices]),batch.old_logp[indices],
                advantage[indices],clip_range,weights=batch.weights[indices])
            if entropy_coefficient:
                actor_loss-=entropy_coefficient*(batch.weights[indices]*distribution.entropy()).mean()
            am=step_loss(actor_loss,actor.parameters(),actor_optimizer,max_grad_norm=max_grad_norm)
            vm=step_loss(value_loss(critic(batch.observations[indices]),batch.targets[indices]),
                         critic.parameters(),critic_optimizer,max_grad_norm=max_grad_norm)
            history.append(dict(epoch=epoch,actor_loss=am['loss'],value_loss=vm['loss'],
                                gradient_norm=am['gradient_norm'],critic_gradient_norm=vm['gradient_norm']))
        if stopped:break
    return dict(diagnostics(actor,batch,clip_range),actor_updates=len(history),critic_updates=len(history),
                epochs_started=epochs_started,early_stopped=stopped,minibatches=history)
