import importlib.util
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from lunarlander.train import Config,ScheduledConfig,config_from_dict,train,update


class SerializationTests(unittest.TestCase):
    def test_original_configs_keep_their_original_shape(self):
        old=asdict(Config())
        self.assertNotIn('actor_lr_schedule',old)
        self.assertEqual(asdict(config_from_dict(old)),old)
        scheduled=ScheduledConfig(actor_lr_schedule='unknown')
        with self.assertRaisesRegex(ValueError,'actor_lr_schedule'):scheduled.validate()


@unittest.skipUnless(importlib.util.find_spec('Box2D'),'install the lander extra')
class ScheduleTests(unittest.TestCase):
    def test_optimizer_receives_packet_start_schedule(self):
        cfg=ScheduledConfig(mode='ppo',device='cpu',seed=96,budget=24,num_envs=2,
            rollout_length=4,epochs=1,minibatch_size=4,actor_lr=.0003,
            eval_interval=5,eval_episodes=1,eval_cap=2)
        rates=[]
        def record(actor,critic,ao,co,batch,cfg,cycle):
            rates.append(ao.param_groups[0]['lr'])
            return update(actor,critic,ao,co,batch,cfg,cycle)
        with tempfile.TemporaryDirectory() as root,patch('lunarlander.train.update',side_effect=record):
            raw=train(cfg,Path(root)/'linear')
        for got,want in zip(rates,[.0003,.0002,.0001]):self.assertAlmostEqual(got,want)
        self.assertEqual([r['packet_start'] for r in raw['updates']],[0,8,16])
        self.assertEqual([r['actor_lr'] for r in raw['updates']],rates)

    def test_four_stream_packet_contains_four_complete_episodes(self):
        import numpy as np
        from common.networks import CategoricalMLPPolicy
        from lunarlander.collection import VectorCollector
        class Env:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def reset(self,seed):self.t=0;self.length=2+seed%3;return np.zeros(8,dtype=np.float32),{}
            def step(self,action):
                self.t+=1
                return np.zeros(8,dtype=np.float32),1.,self.t==self.length,False,{'outcome':'landed'}
        actor=CategoricalMLPPolicy(8,4,device='cpu')
        collector=VectorCollector(actor,count=4,seed=0,env_factory=lambda **kw:Env())
        try:
            collector.begin_packet(True);streams=collector.collect(100)
            self.assertTrue(collector.packet_complete)
            self.assertEqual([len(s) for s in streams],[2,3,4,2])
            self.assertTrue(all(s[0].t==0 and s[-1].terminated for s in streams))
            self.assertTrue(all(not r.terminated for s in streams for r in s[:-1]))
            self.assertEqual(collector.interactions,11)
        finally:collector.close()
