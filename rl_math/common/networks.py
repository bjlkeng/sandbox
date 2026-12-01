"""Small neural policy and value primitives shared by vector-observation games."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from common.policy import Policy


def _mlp(observation_size, output_size, hidden_sizes, device, dtype):
    sizes = (observation_size, *hidden_sizes, output_size)
    if any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("observation, output, and hidden sizes must be positive integers")
    if not torch.empty((), device="cpu", dtype=dtype).is_floating_point():
        raise ValueError("network dtype must be floating point")
    device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    layers = []
    for index, (inputs, outputs) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(inputs, outputs, device=device, dtype=dtype))
        if index < len(sizes)-2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def _forward(network, observations):
    # Moving/casting a tensor retains its graph. Models follow ordinary Module.to
    # semantics; CPU arrays/lists can also be supplied at the environment boundary.
    reference = network[0].weight
    x = torch.as_tensor(observations, dtype=reference.dtype, device=reference.device)
    if x.ndim < 1 or x.shape[-1] != network[0].in_features or not x.numel() or not torch.isfinite(x).all():
        raise ValueError("supply finite observations with shape (..., observation_size)")
    output = network(x)
    if not torch.isfinite(output).all():
        raise ValueError("network outputs must be finite")
    return output


class CategoricalMLPPolicy(nn.Module, Policy[Tensor]):
    """Vector observations -> action logits -> a categorical policy.

    Default architecture: observation_size -> 64 tanh -> 64 tanh -> action_size.
    hidden_sizes can select smaller worked examples (empty means linear).
    forward returns unnormalized logits with shape (..., action_size).
    probabilities/log_probabilities retain the graph and implement Policy.

    distribution(observations) exposes PyTorch Categorical: sample() draws
    integer actions, log_prob(actions) selects their log-probabilities, and
    entropy() reports -sum_a p_a log(p_a). The caller owns RNG seeding and
    draws. Constructing a distribution or evaluating the policy does not draw
    actions or update weights. Model construction uses PyTorch's usual random
    initialization, so seed before constructing models for reproducible weights.
    Categorical samples are discrete and do not carry a pathwise gradient;
    log_prob retains the score-function graph under this unchanged policy.

    Parameters use float32 and prefer CUDA by default; pass device="cpu" for
    reference checks and dtype=torch.float64 for hand/finite-difference checks.
    Inputs are cast/moved to the current model dtype/device, including after
    Module.to(...). Single observations (D,) and batches (...,D) are supported.
    Action indices follow the environment's agreed order, 0..action_size-1.
    """

    def __init__(self, observation_size: int, action_size: int, *,
                 hidden_sizes: Sequence[int] = (64, 64),
                 device: str | torch.device | None = None,
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        self.network = _mlp(observation_size, action_size, tuple(hidden_sizes), device, dtype)

    def forward(self, observations: Tensor) -> Tensor:
        return _forward(self.network, observations)

    def probabilities(self, observations: Tensor) -> Tensor:
        return torch.softmax(self(observations), dim=-1)

    def log_probabilities(self, observations: Tensor) -> Tensor:
        return torch.log_softmax(self(observations), dim=-1)

    def distribution(self, observations: Tensor) -> Categorical:
        return Categorical(logits=self(observations))


class ValueMLP(nn.Module):
    """Vector observations -> one scalar return prediction per observation.

    Uses the same default hidden sizes/activation/device/dtype as the policy,
    but owns entirely separate parameters. The final layer is linear: values
    may be negative or greater than one and are not probabilities. For shape
    (D,) return a scalar tensor; for (...,D) return (...), preserving singleton
    batch dimensions. Gradients remain available for a future critic update;
    actor estimators must detach value targets as their contracts require.
    This module evaluates predictions only and does not fit or update them.
    """

    def __init__(self, observation_size: int, *, hidden_sizes: Sequence[int] = (64, 64),
                 device: str | torch.device | None = None,
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        self.network = _mlp(observation_size, 1, tuple(hidden_sizes), device, dtype)

    def forward(self, observations: Tensor) -> Tensor:
        return _forward(self.network, observations).squeeze(-1)
