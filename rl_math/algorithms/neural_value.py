"""A detached Monte Carlo/bootstrapped value-regression target."""
import torch

def value_loss(predictions, targets):
    targets=torch.as_tensor(targets,dtype=predictions.dtype,device=predictions.device).detach()
    if predictions.shape!=targets.shape or not predictions.numel() or not torch.isfinite(predictions).all() or not torch.isfinite(targets).all():
        raise ValueError("supply matching nonempty finite predictions/targets")
    return (predictions-targets).square().mean()
