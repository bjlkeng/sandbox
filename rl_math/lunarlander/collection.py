"""Synchronous independent Box2D streams, one batched policy call per round."""
from contextlib import ExitStack
from dataclasses import dataclass
import numpy as np
import torch
from lunarlander.environment import make_env


@dataclass(frozen=True)
class Step:
    observation: tuple
    action: int
    reward: float
    next_observation: tuple
    terminated: bool
    truncated: bool
    episode_id: int
    t: int
    reset_seed: int


class VectorCollector:
    """Policies stay fixed throughout a packet. No autoresets or worker agents.

    Each stream owns a physical episode/time counter. Pending sampled actions
    survive a mid-round evaluation pause, so evaluation cadence cannot consume
    training RNG or change the next round's batch shape. Reset lazily and retain
    each actual final observation. MC packets stop each stream after one episode.
    """
    def __init__(self, policy, *, count=16, seed=0, env_factory=make_env):
        self.stack = ExitStack()
        self.envs = [self.stack.enter_context(env_factory(training=True)) for _ in range(count)]
        self.policy, self.seed = policy, seed
        self.generator = torch.Generator(device=next(policy.parameters()).device).manual_seed(1000000+seed)
        self.observations = [None]*count
        self.episode_numbers, self.times = [-1]*count, [0]*count
        self.returns = [0.]*count
        self.interactions, self.finished_episodes = 0, []
        self.pending = []
        self.begin_packet(False)

    def close(self):
        self.stack.close()

    def begin_packet(self, complete_episodes):
        if self.pending:
            raise ValueError('policy update cannot occur with pending old-policy actions')
        self.complete_episodes = complete_episodes
        self.done = [False]*len(self.envs)

    @property
    def packet_complete(self):
        return self.complete_episodes and all(self.done)

    @torch.no_grad()
    def collect(self, count):
        records = [[] for _ in self.envs]
        used = 0
        while used < count and not self.packet_complete:
            if not self.pending:
                active = [i for i in range(len(self.envs)) if not self.done[i]]
                for i in active:
                    if self.observations[i] is None:
                        self.episode_numbers[i] += 1
                        reset_seed = self.reset_seed(i)
                        self.observations[i] = self.envs[i].reset(seed=reset_seed)[0]
                        self.times[i], self.returns[i] = 0, 0.
                probabilities = self.policy.probabilities(np.asarray([self.observations[i] for i in active]))
                actions = torch.multinomial(probabilities, 1, generator=self.generator).flatten().cpu().tolist()
                self.pending = list(zip(active, actions))
            take = min(len(self.pending), count-used)
            for i, action in self.pending[:take]:
                obs = self.observations[i]
                successor, reward, terminated, truncated, info = self.envs[i].step(action)
                if not np.isfinite(reward) or not np.isfinite(successor).all():
                    raise ValueError('nonfinite environment transition')
                records[i].append(Step(tuple(map(float,obs)), action, float(reward), tuple(map(float,successor)),
                    bool(terminated), bool(truncated), i*1000000+self.episode_numbers[i], self.times[i], self.reset_seed(i)))
                self.times[i] += 1; self.returns[i] += reward
                self.observations[i] = None if terminated or truncated else successor
                if terminated or truncated:
                    self.finished_episodes.append(dict(seed=self.reset_seed(i), length=self.times[i],
                        return_=float(self.returns[i]), outcome=info['outcome']))
                    self.done[i] = self.complete_episodes
            self.pending = self.pending[take:]
            used += take; self.interactions += take
        return records

    def reset_seed(self, i):
        return self.seed*10000000+i*100000+self.episode_numbers[i]
