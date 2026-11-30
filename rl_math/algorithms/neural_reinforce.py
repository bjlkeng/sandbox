"""Transparent losses and optimizer steps for complete on-policy episodes."""

import math
import torch
from common.returns import discounted_returns, reward_to_go_weights


def reinforce_loss(log_probabilities, rewards, gamma=1., *, mode="full_return", baselines=None):
    """Negative mean of complete-episode G_0 * sum(log pi).

    Each input row is one nonempty COMPLETE task episode under the unchanged
    collecting policy. Full return has no extra outer gamma**t. Recorded rewards
    detach; only fresh selected-action log probabilities keep their graph.
    mode="reward_to_go" instead uses gamma**t * G_t, preserving the outer
    episode-time discount and the same mean of episode sums. It removes past
    rewards from each action's signal. A rollout cutoff or external truncation
    is not a completed task return. baselines optionally subtracts frozen
    state-only predictions from reward-to-go; their graphs detach. The caller
    obtains these predictions BEFORE fitting this batch, then fits afterward.
    This statistical ordering is required in addition to graph detachment.
    """
    if mode not in ("full_return", "reward_to_go"):
        raise ValueError("mode must be full_return or reward_to_go")
    if not log_probabilities or len(log_probabilities)!=len(rewards):
        raise ValueError('supply matching nonempty episode lists')
    if baselines is not None and (mode!="reward_to_go" or len(baselines)!=len(rewards)):
        raise ValueError("baselines require reward_to_go and one row per episode")
    losses=[]
    for index, (logp, observed) in enumerate(zip(log_probabilities,rewards)):
        r=observed.detach().cpu().tolist() if isinstance(observed,torch.Tensor) else list(observed)
        if logp.ndim!=1 or len(logp)!=len(r) or not len(r) or not torch.isfinite(logp).all():
            raise ValueError('one finite selected log probability per reward')
        target=discounted_returns(r,gamma)[0]
        if not math.isfinite(target):raise ValueError('returns must be finite')
        # Full G0 weights every action; causal reward-to-go uses gamma**t * G_t.
        weights=(torch.full_like(logp,target) if mode=="full_return" else
                 logp.new_tensor(reward_to_go_weights(r,gamma)))
        if baselines is not None:
            b=torch.as_tensor(baselines[index],dtype=logp.dtype,device=logp.device).detach()
            if b.shape!=logp.shape or not torch.isfinite(b).all():raise ValueError("one finite baseline per action")
            times=torch.arange(len(logp),dtype=logp.dtype,device=logp.device)
            weights=weights-gamma**times*b
        if not torch.isfinite(weights).all():raise ValueError("weights must be finite")
        losses.append(-torch.dot(weights,logp))
    return torch.stack(losses).mean()


def step_loss(loss, parameters, optimizer, *, max_grad_norm=None):
    """One explicit descent step; report the gradient norm BEFORE clipping."""
    parameters=tuple(parameters)
    owned={id(p) for group in optimizer.param_groups for p in group['params']}
    if owned!={id(p) for p in parameters}:raise ValueError('optimizer must own exactly these parameters')
    if loss.ndim or not torch.isfinite(loss):raise ValueError('loss must be a finite scalar')
    if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm<=0):
        raise ValueError('max_grad_norm must be positive')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradients=[p.grad for p in parameters if p.grad is not None]
    if not gradients:raise ValueError('loss must reach the supplied parameters')
    norm=torch.linalg.vector_norm(torch.stack([g.detach().norm() for g in gradients]))
    if not torch.isfinite(norm):raise ValueError('gradient must be finite')
    if max_grad_norm is not None:torch.nn.utils.clip_grad_norm_(parameters,max_grad_norm,error_if_nonfinite=True)
    optimizer.step()
    return {'loss':loss.detach().item(),'gradient_norm':norm.item()}
