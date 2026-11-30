"""Single-environment records with pre-reset successors and original episode time."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch


@dataclass(frozen=True)
class Step:
    observation: tuple[float, ...]
    action: int
    reward: float
    next_observation: tuple[float, ...]
    terminated: bool
    truncated: bool
    episode_id: int
    t: int
    reset_seed: int


def _observation(value):
    x = np.asarray(value, dtype=np.float32)
    if x.shape != (4,) or not np.isfinite(x).all():
        raise ValueError("CartPole observations must be four finite numbers")
    return tuple(float(v) for v in x)


class Collector:
    """Caller owns the environment/policy; updates occur only BETWEEN calls.

    A cutoff leaves the current observation/time in place for continuation.
    Termination/truncation retains the actual final observation in the record,
    and resets lazily before the next action. No autoreset wrapper is supported.
    The dedicated Torch generator prevents evaluation draws from consuming the
    training action stream. Each reset uses seed_base + episode_id.
    """
    def __init__(self, env, policy, *, seed_base=0, action_seed=1):
        if type(seed_base) is not int or seed_base < 0 or type(action_seed) is not int or action_seed < 0:
            raise ValueError("seeds must be nonnegative integers")
        self.env, self.policy, self.seed_base = env, policy, seed_base
        self.generator = torch.Generator(device=next(policy.parameters()).device).manual_seed(action_seed)
        self.observation, self.episode_id, self.t, self.interactions = None, -1, 0, 0

    def collect_steps(self, count, *, stop_at_boundary=False):
        if type(count) is not int or count < 0:
            raise ValueError("count must be a nonnegative integer")
        records = []
        for _ in range(count):
            if self.observation is None:
                self.episode_id += 1
                observation, _ = self.env.reset(seed=self.seed_base+self.episode_id)
                self.observation, self.t = _observation(observation), 0
            with torch.no_grad():
                probabilities = self.policy.probabilities(self.observation)
                action = int(torch.multinomial(probabilities, 1, generator=self.generator).item())
            successor, reward, terminated, truncated, _ = self.env.step(action)
            successor = _observation(successor)
            if not np.isfinite(reward):
                raise ValueError("rewards must be finite")
            records.append(Step(self.observation, action, float(reward), successor,
                                bool(terminated), bool(truncated), self.episode_id, self.t,
                                self.seed_base+self.episode_id))
            self.t += 1
            self.interactions += 1
            self.observation = None if terminated or truncated else successor
            if stop_at_boundary and (terminated or truncated):
                break
        return records

    def collect_episodes(self, count, *, max_steps=None):
        """Return (completed segments, unfinished tail), keeping a budget cutoff.

        Start at an episode boundary. A truncation is a completed collection
        segment, not a genuine terminal task; learners must inspect its flags.
        The unfinished tail is never silently converted to a completed return.
        """
        if type(count) is not int or count < 1:
            raise ValueError("count must be a positive integer")
        if max_steps is not None and (type(max_steps) is not int or max_steps < 0):
            raise ValueError("max_steps must be a nonnegative integer")
        if self.observation is not None and self.t:
            raise ValueError("complete-episode collection must start at an episode boundary")
        episodes, tail, used = [], [], 0
        while len(episodes) < count and (max_steps is None or used < max_steps):
            step, = self.collect_steps(1)
            tail.append(step)
            used += 1
            if step.terminated or step.truncated:
                episodes.append(tail)
                tail = []
        return episodes, tail


def main(argv=None):
    from common.networks import CategoricalMLPPolicy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists():parser.error('choose a new output directory')
    torch.manual_seed(args.seed)
    policy = CategoricalMLPPolicy(4,2,device=args.device)
    started = perf_counter()
    with gym.make('CartPole-v1') as env:
        collector = Collector(env,policy,seed_base=args.seed,action_seed=args.seed+100000)
        records = collector.collect_steps(args.steps)
    raw = {'config': vars(args)|{'output_dir':str(args.output_dir)}, 'steps':[asdict(s) for s in records],
           'interactions':collector.interactions,'seconds':perf_counter()-started,
           'versions':{'python':platform.python_version(),'torch':torch.__version__,'gymnasium':gym.__version__}}
    args.output_dir.mkdir(parents=True,exist_ok=False)
    (args.output_dir/'rollout.json').write_text(json.dumps(raw,indent=2)+'\n')
    print(f'Saved {len(records)} transitions to {args.output_dir}; {raw["seconds"]:.3f}s')


if __name__=='__main__':main()
