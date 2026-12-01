import unittest
import gymnasium as gym
import numpy as np
import torch
from common.networks import CategoricalMLPPolicy
from cartpole.rollouts import Collector

class FakeEnv:
    def __init__(self, ending='terminated', length=2):self.ending,self.length=ending,length
    def reset(self,seed=None):self.t=0;return np.array([seed,0,0,0],dtype=np.float32),{}
    def step(self,action):
        self.t+=1
        return np.full(4,self.t,dtype=np.float32),1.,self.t==self.length and self.ending=='terminated',self.t==self.length and self.ending=='truncated',{}

class CollectorTests(unittest.TestCase):
    def policy(self):
        policy=CategoricalMLPPolicy(4,2,hidden_sizes=(),device='cpu')
        with torch.no_grad():
            policy.network[0].weight.zero_();policy.network[0].bias.zero_()
        return policy
    def test_boundary_records_final_observation_before_lazy_reset(self):
        for ending in ('terminated','truncated'):
            collector=Collector(FakeEnv(ending),self.policy(),seed_base=10)
            steps=collector.collect_steps(5)
            self.assertEqual([s.t for s in steps],[0,1,0,1,0])
            self.assertEqual([s.episode_id for s in steps],[0,0,1,1,2])
            self.assertEqual(steps[1].next_observation,(2.,)*4)
            self.assertEqual(steps[2].observation,(11.,0.,0.,0.))
            self.assertEqual(getattr(steps[1],ending),True)
            self.assertEqual(collector.interactions,5)
    def test_cutoff_continues_time_and_complete_collection_preserves_tail(self):
        collector=Collector(FakeEnv(length=5),self.policy())
        first=collector.collect_steps(2);second=collector.collect_steps(2)
        self.assertEqual([s.t for s in first+second],[0,1,2,3])
        self.assertEqual(first[-1].next_observation,second[0].observation)
        self.assertFalse(first[-1].terminated or first[-1].truncated)
        with self.assertRaises(ValueError):collector.collect_episodes(1)
        collector=Collector(FakeEnv(length=3),self.policy())
        episodes,tail=collector.collect_episodes(3,max_steps=7)
        self.assertEqual([len(e) for e in episodes],[3,3]);self.assertEqual(len(tail),1)
        self.assertEqual(tail[0].t,0);self.assertEqual(collector.interactions,7)
    def test_seeded_gym_collection_and_separate_evaluation_stream(self):
        policy=self.policy()
        with gym.make('CartPole-v1') as a,gym.make('CartPole-v1') as b,gym.make('CartPole-v1') as ev:
            one=Collector(a,policy,seed_base=3,action_seed=4)
            two=Collector(b,policy,seed_base=3,action_seed=4)
            first=one.collect_steps(10)
            Collector(ev,policy,seed_base=900,action_seed=901).collect_steps(20)
            self.assertEqual(first+one.collect_steps(10),two.collect_steps(20))
            self.assertTrue(all(len(s.observation)==4 and s.action in (0,1) for s in first))
    def test_stop_at_boundary_and_zero_budget(self):
        collector=Collector(FakeEnv(length=2),self.policy())
        self.assertEqual(len(collector.collect_steps(20,stop_at_boundary=True)),2)
        self.assertEqual(collector.collect_episodes(2,max_steps=0),([],[]))
        for n in (-1,True,1.2):
            with self.assertRaises(ValueError):collector.collect_steps(n)

if __name__=='__main__':unittest.main()
