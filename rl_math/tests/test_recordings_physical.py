from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from common.networks import CategoricalMLPPolicy, ValueMLP
from recordings import export_gif, load_recording, save_recording
from recordings.physical import capture_checkpoint, from_explorer, render_cartpole, render_lunarlander


def packet(clips,method='full_return'):
    for i,t in enumerate(clips):
        t.update(example=i,train_interactions=0,checkpoint='initial.pt',saved_evaluation_matches=True)
    return dict(timestep_seconds=.02,cap=500,selection='First two evaluation episodes',
        methods={method:{'label':method}},traces={method:{'0':{'0':clips}}})


class CartPoleRecordingTests(unittest.TestCase):
    def setUp(self):
        from cartpole.evaluation import evaluate
        from cartpole.explorer import trace_actor
        from cartpole.train import TrainConfig
        torch.manual_seed(29);self.actor=CategoricalMLPPolicy(4,2,device='cpu')
        self.cfg=TrainConfig(mode='full_return',device='cpu');self.evaluation=evaluate(self.actor,[31,32,33],action_seed=900000000)
        self.evaluation['train_interactions']=0
        self.run=dict(config=asdict(self.cfg),versions={},evaluations=[self.evaluation])
        self.clips=trace_actor(self.actor,[31,32],action_seed=900000000)

    def test_opt_in_rewards_preserve_existing_capture_and_flags(self):
        from cartpole.explorer import trace_actor
        fresh=trace_actor(self.actor,[31,32],action_seed=900000000,include_rewards=True)
        self.assertEqual([{k:v for k,v in c.items() if k!='rewards'} for c in fresh],self.clips)
        data=packet(self.clips)
        record=from_explorer(data,'CartPole-v1','full_return',0,0,run=self.run)
        self.assertEqual([e.return_ for e in record.episodes],self.evaluation['returns'][:2])
        self.assertEqual([e.length for e in record.episodes],self.evaluation['lengths'][:2])
        self.assertTrue(all(e.terminated for e in record.episodes))

    def test_saved_checkpoint_capture_does_not_consume_caller_rng(self):
        from cartpole.train import save_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'full_return/seed0';folder.mkdir(parents=True)
            save_checkpoint(folder/'initial.pt',self.actor,ValueMLP(4,device='cpu'),self.cfg,0)
            (folder/'metrics.json').write_text(json.dumps(self.run))
            before=torch.random.get_rng_state().clone()
            record=capture_checkpoint(tmp,'CartPole-v1','full_return',0,0,device='cpu')
            self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
            self.assertEqual([e.return_ for e in record.episodes],self.evaluation['returns'][:2])
            self.assertFalse(record.metadata['capture_notes'])

    def test_saved_data_export_has_no_policy_or_environment_dependency(self):
        record=from_explorer(packet(self.clips),'CartPole-v1','full_return',0,0,run=self.run)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_recording(record,root/'record.json')
            with patch('gymnasium.make',side_effect=AssertionError('no physics')),patch('torch.load',side_effect=AssertionError('no model')):
                restored=load_recording(root/'record.json')
                a=export_gif(restored,render_cartpole,root/'a/episode.gif',width=320,height=240)
                export_gif(restored,render_cartpole,root/'b/episode.gif',width=320,height=240)
            self.assertEqual((root/'a/episode.gif').read_bytes(),(root/'b/episode.gif').read_bytes())
            self.assertEqual(a['selected_steps'][-1],record.episodes[0].length)
        bad=packet(self.clips);bad['traces']['full_return']['0']['0'][0]['environment_seed']=999
        with self.assertRaisesRegex(ValueError,'differs'):from_explorer(bad,'CartPole-v1','full_return',0,0,run=self.run)


@unittest.skipUnless(importlib.util.find_spec('Box2D'),'install the lander extra')
class LunarRecordingTests(unittest.TestCase):
    def test_fresh_capture_keeps_observations_rewards_and_old_payload(self):
        from lunarlander.evaluation import evaluate
        from lunarlander.explorer import capture_actor
        from lunarlander.train import Config
        torch.manual_seed(40);actor=CategoricalMLPPolicy(8,4,device='cpu')
        cfg=Config(device='cpu',eval_cap=8,eval_episodes=3)
        expected=evaluate(actor,[51,52,53],cap=8)
        plain,steps=capture_actor(actor,expected)
        fresh,fresh_steps=capture_actor(actor,expected,include_observations=True)
        self.assertEqual(steps,24);self.assertEqual(fresh_steps,steps)
        extras={'observations','rewards','terminated','truncated'}
        self.assertEqual([{k:v for k,v in t.items() if k not in extras} for t in fresh],plain)
        run=dict(config=asdict(cfg),versions={},evaluations=[dict(expected,train_interactions=0)])
        record=from_explorer(packet(fresh,'ppo'),'LunarLander-v3','ppo',0,0,run=run)
        self.assertEqual(len(record.episodes[0].states[0]['observation']),8)
        self.assertTrue(record.episodes[0].truncated)
        self.assertFalse(record.metadata['capture_notes'])
        with tempfile.TemporaryDirectory() as tmp:
            result=export_gif(record,render_lunarlander,Path(tmp)/'episode.gif',width=480,height=320,stride=3)
            self.assertEqual(result['selected_steps'],[0,3,6,8])

    def test_legacy_lunar_missing_observations_are_explicit(self):
        from lunarlander.evaluation import evaluate
        from lunarlander.explorer import capture_actor
        from lunarlander.train import Config
        torch.manual_seed(41);actor=CategoricalMLPPolicy(8,4,device='cpu')
        expected=evaluate(actor,[51,52,53],cap=5);clips,_=capture_actor(actor,expected)
        run=dict(config=asdict(Config(device='cpu',eval_cap=5)),versions={},evaluations=[dict(expected,train_interactions=0)])
        record=from_explorer(packet(clips,'ppo'),'LunarLander-v3','ppo',0,0,run=run)
        self.assertIsNone(record.episodes[0].states[0]['observation'])
        self.assertIn('observations unavailable',record.metadata['capture_notes'][0])
        self.assertAlmostEqual(record.episodes[0].return_,expected['returns'][0])


if __name__=='__main__':unittest.main()
