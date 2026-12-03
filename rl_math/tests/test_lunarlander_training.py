import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import torch
from common.networks import CategoricalMLPPolicy, ValueMLP
from lunarlander.collection import Step, VectorCollector
from lunarlander.train import Config, freeze_packet, train


class PacketTests(unittest.TestCase):
    def setUp(self):
        self.actor = CategoricalMLPPolicy(8,4,hidden_sizes=(),device='cpu')
        self.critic = ValueMLP(8,hidden_sizes=(),device='cpu')
        with torch.no_grad():
            for p in self.critic.parameters(): p.zero_()

    def stream(self, rewards, episode, terminal=False):
        return [Step((0.,)*8,0,r,(0.,)*8,terminal and i==len(rewards)-1,False,episode,i,episode)
                for i,r in enumerate(rewards)]

    def test_gae_never_crosses_vector_streams_and_mc_rejects_cutoffs(self):
        streams=[self.stream([1,2],0),self.stream([10,20],1)]
        batch=freeze_packet(self.actor,self.critic,streams,Config(mode='gae',gamma=1,gae_lambda=1))
        torch.testing.assert_close(batch.advantages,torch.tensor([3.,2.,30.,20.]))
        torch.testing.assert_close(batch.weights,torch.ones(4))
        self.assertFalse(batch.targets.requires_grad)
        with self.assertRaisesRegex(ValueError,'complete'):
            freeze_packet(self.actor,self.critic,streams,Config(mode='baseline'))

    def test_mc_targets_use_complete_discounted_returns_and_prefit_values(self):
        streams=[self.stream([1,2],0,True),self.stream([10],1,True)]
        batch=freeze_packet(self.actor,self.critic,streams,Config(mode='baseline',gamma=.5))
        torch.testing.assert_close(batch.targets,torch.tensor([2.,2.,10.]))
        before=batch.advantages.clone()
        with torch.no_grad():
            for p in self.critic.parameters():p.add_(100)
        torch.testing.assert_close(batch.advantages,before)


@unittest.skipUnless(importlib.util.find_spec('Box2D'),'install the lander extra')
class RunnerTests(unittest.TestCase):
    def test_collection_pause_keeps_actions_and_original_times(self):
        actor=CategoricalMLPPolicy(8,4,device='cpu')
        a=VectorCollector(actor,count=2,seed=92)
        b=VectorCollector(actor,count=2,seed=92)
        try:
            whole=a.collect(30)
            first,second=b.collect(7),b.collect(23)
            self.assertEqual(whole,[x+y for x,y in zip(first,second)])
            self.assertEqual(a.interactions,30)
            self.assertEqual(whole[0][-1].t,14)
        finally:
            a.close();b.close()

    def test_evaluation_cadence_does_not_change_updates_or_weights(self):
        cfg=Config(mode='ppo',device='cpu',seed=93,budget=24,num_envs=2,rollout_length=4,
                   epochs=2,minibatch_size=4,eval_interval=8,eval_episodes=2,eval_cap=5)
        with tempfile.TemporaryDirectory() as root:
            a,b=Path(root)/'a',Path(root)/'b'
            one=train(cfg,a);two=train(replace(cfg,eval_interval=5),b)
            self.assertEqual(one['updates'],two['updates'])
            self.assertEqual(one['train_interactions'],24)
            for model in ('actor','critic'):
                x=torch.load(a/'checkpoints/step00000024.pt',weights_only=True)[model]
                y=torch.load(b/'checkpoints/step00000024.pt',weights_only=True)[model]
                for key in x:torch.testing.assert_close(x[key],y[key],rtol=0,atol=0)
            self.assertEqual(one['status'],'complete')

    def test_incomplete_mc_tail_is_saved_without_a_fake_return(self):
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'mc'
            raw=train(Config(mode='baseline',device='cpu',seed=94,budget=3,num_envs=2,
                             eval_interval=2,eval_episodes=1,eval_cap=2),output)
            self.assertEqual(raw['actor_updates'],0)
            self.assertEqual(raw['unupdated_transitions'],3)
            pending=json.loads((output/'pending.json').read_text())
            self.assertEqual(sum(map(len,pending)),3)
            with self.assertRaises(FileExistsError):
                train(Config(device='cpu'),output)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_actual_cuda_collection_targets_and_optimizer(self):
        with tempfile.TemporaryDirectory() as root:
            raw=train(Config(mode='gae',device='cuda',seed=95,budget=8,num_envs=2,rollout_length=4,
                             eval_interval=8,eval_episodes=1,eval_cap=2),Path(root)/'cuda')
            self.assertEqual(raw['device'],'cuda:0')
            self.assertEqual(raw['actor_updates'],1)
            self.assertEqual(raw['critic_updates'],4)
