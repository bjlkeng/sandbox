"""Neural actor/critic losses from fixed rollout-time value predictions."""
import math
import torch
from algorithms.advantages import one_step_td_advantages, n_step_advantages, gae_advantages
from algorithms.neural_value import value_loss


def actor_critic_losses(logp,rewards,values,next_values,terminated,truncated,times,gamma=1.,*,episode_count=1,n=1,lambda_=None,normalize_advantages=False,entropy=None,entropy_coefficient=0.):
    """n-step/GAE actor signal and value regression, with separate detached targets.

    Actor sums outer gamma**original_episode_t over each supplied episode
    segment, then averages segments/episodes using explicit episode_count.
    n selects the number of observed rewards before bootstrapping; n=1 is TD.
    It never averages transitions. The single-environment runner supplies one
    segment per update, and the policy can change between segments; this is
    training, not an exact frozen complete-episode gradient experiment.
    """
    if type(episode_count) is not int or episode_count<1:raise ValueError('positive episode_count required')
    times=torch.as_tensor(times,device=logp.device)
    truncated=torch.as_tensor(truncated,device=logp.device)
    if times.shape!=logp.shape or times.dtype not in (torch.int32,torch.int64) or (times<0).any():
        raise ValueError('one nonnegative original episode time per action')
    if truncated.shape!=logp.shape or truncated.dtype!=torch.bool:raise ValueError('boolean truncation mask required')
    if logp.ndim!=1 or not logp.numel() or not torch.isfinite(logp).all():raise ValueError('finite nonempty logp vector required')
    values=torch.as_tensor(values,dtype=logp.dtype,device=logp.device)
    if type(n) is not int or n<1:raise ValueError('n must be a positive integer')
    if lambda_ is not None:
        advantage=gae_advantages(rewards,values,next_values,terminated,truncated,gamma,lambda_=lambda_)
    elif n==1:
        advantage=one_step_td_advantages(rewards,values,next_values,terminated,gamma)
    else:
        advantage=n_step_advantages(rewards,values,next_values,terminated,truncated,gamma,n=n)
    if advantage.shape!=logp.shape:raise ValueError('one advantage per action')
    target=(advantage+values.detach()).detach()
    actor_advantage=advantage
    if normalize_advantages:
        actor_advantage=(advantage-advantage.mean())/(advantage.std(correction=0)+1e-8)
    actor_loss=-(gamma**times*actor_advantage*logp).sum()/episode_count
    if not math.isfinite(entropy_coefficient) or entropy_coefficient<0:raise ValueError('invalid entropy coefficient')
    if entropy_coefficient:
        if entropy is None or entropy.shape!=logp.shape or not torch.isfinite(entropy).all():
            raise ValueError('one finite entropy per action required')
        actor_loss=actor_loss-entropy_coefficient*(gamma**times*entropy).sum()/episode_count
    critic_loss=value_loss(values,target)
    return actor_loss,critic_loss,advantage,target
