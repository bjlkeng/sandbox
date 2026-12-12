"""Separate seeded evaluations with batched inference and per-episode RNGs."""
from contextlib import ExitStack
import numpy as np
import torch
from lunarlander.environment import make_env, OUTCOMES


@torch.no_grad()
def evaluate(policy, seeds, *, action_seed=900000000, greedy=False, cap=1000, observer=None):
    """Return every result, not just its average. Never consume training RNG.

    Each episode owns a NumPy action RNG derived from (action_seed, reset seed).
    Changing evaluation batch size or replaying one episode preserves its draws.
    Box2D is stepped on CPU; policy inference stays on the policy's device.
    An optional read-only observer records (index, env, action, reward, info)
    at reset (action=None) and after each transition; it must not mutate state.
    Observer info includes an owned observation list and actual ending flags.
    """
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError('distinct nonnegative evaluation seeds required')
    returns, lengths = np.zeros(len(seeds)), np.zeros(len(seeds), dtype=int)
    outcomes = [None] * len(seeds)
    generators = [np.random.default_rng(np.random.SeedSequence([action_seed, s])) for s in seeds]
    with ExitStack() as stack:
        envs = [stack.enter_context(make_env(cap=cap)) for _ in seeds]
        observations = [env.reset(seed=seed)[0] for env, seed in zip(envs, seeds)]
        if observer is not None:
            for i,env in enumerate(envs):
                observer(i,env,None,0.,dict(observation=observations[i].tolist(),terminated=False,truncated=False))
        active = list(range(len(seeds)))
        while active:
            probabilities = policy.probabilities(np.asarray([observations[i] for i in active])).cpu().numpy()
            for i, p in zip(active, probabilities):
                p = np.asarray(p, dtype=float); p /= p.sum()
                action = int(p.argmax() if greedy else generators[i].choice(4, p=p))
                observations[i], reward, terminated, truncated, info = envs[i].step(action)
                returns[i] += reward; lengths[i] += 1
                if observer is not None:
                    observer(i,envs[i],action,float(reward),dict(info,observation=observations[i].tolist(),
                             terminated=bool(terminated),truncated=bool(truncated)))
                if terminated or truncated:
                    outcomes[i] = info['outcome']
            active = [i for i in active if outcomes[i] is None]
    return dict(seeds=seeds, returns=returns.tolist(), lengths=lengths.tolist(), outcomes=outcomes,
                interactions=int(lengths.sum()), mean_return=float(returns.mean()),
                rates={k: outcomes.count(k)/len(seeds) for k in OUTCOMES},
                mode='greedy' if greedy else 'stochastic', action_seed=action_seed, cap=cap)
