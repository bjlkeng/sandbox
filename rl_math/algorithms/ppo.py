"""PPO-Clip surrogate: a changed actor objective with fixed advantage estimates."""
import math
import torch


def clipped_surrogate(new_logp, old_logp, advantages, clip_range=.2):
    """Per-transition min(r*A, clip(r,1-eps,1+eps)*A), to MAXIMIZE.

    Only new_logp retains a graph. Clipping removes incentives in one direction
    depending on the advantage sign; it does not constrain the actual ratio or KL.
    """
    if not math.isfinite(clip_range) or not 0 < clip_range < 1:
        raise ValueError('clip_range must lie in (0,1)')
    if new_logp.ndim != 1 or not new_logp.numel() or not new_logp.is_floating_point():
        raise ValueError('new log-probabilities must be a nonempty floating vector')
    old_logp = torch.as_tensor(old_logp, device=new_logp.device, dtype=new_logp.dtype).detach()
    advantages = torch.as_tensor(advantages, device=new_logp.device, dtype=new_logp.dtype).detach()
    if any(x.shape != new_logp.shape or not torch.isfinite(x).all()
           for x in (new_logp, old_logp, advantages)):
        raise ValueError('one finite new/old log probability and advantage per transition')
    ratio = (new_logp-old_logp).exp()
    if not torch.isfinite(ratio).all():
        raise ValueError('probability ratios must be finite')
    result = torch.minimum(ratio*advantages, ratio.clamp(1-clip_range, 1+clip_range)*advantages)
    if not torch.isfinite(result).all():
        raise ValueError('surrogate values must be finite')
    return result


def ppo_clip_loss(new_logp, old_logp, advantages, clip_range=.2, *, weights=None):
    """Negative weighted MEAN surrogate, for optimizer descent.

    The caller chooses the objective weighting. For a batch of N transitions
    representing E episode segments, weights=(N/E)*gamma**original_episode_t
    makes this mean equal a sum of discounted terms divided by E. Uniform
    minibatches then estimate that same full-batch objective. Weights detach.
    """
    terms = clipped_surrogate(new_logp, old_logp, advantages, clip_range)
    if weights is None:
        weights = torch.ones_like(terms)
    weights = torch.as_tensor(weights, device=terms.device, dtype=terms.dtype).detach()
    if weights.shape != terms.shape or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('one finite nonnegative weight per transition')
    return -(weights*terms).mean()
