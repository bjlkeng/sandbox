from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from cartpole.ppo_train import PPOConfig,train


class PPOTrainTests(unittest.TestCase):
    def test_fresh_packets_counts_checkpoints_and_config_rerun(self):
        cfg=PPOConfig(seed=7,budget=80,device='cpu',rollout_length=32,epochs=2,minibatch_size=16,eval_interval=40,eval_episodes=2)
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            a=train(cfg,Path(tmp)/'a');b=train(PPOConfig(**a['config']),Path(tmp)/'b')
            self.assertEqual(a['train_interactions'],80)
            self.assertEqual(sum(u['collected_transitions'] for u in a['updates']),80)
            self.assertEqual([u['train_interactions'] for u in a['updates']],[32,40,72,80])
            self.assertEqual(a['updates'],b['updates']);self.assertEqual(a['evaluations'],b['evaluations'])
            self.assertEqual([x['train_interactions'] for x in a['checkpoints']],[0,40,80])
            for c in a['checkpoints']:self.assertTrue((Path(tmp)/'a'/c['path']).exists())
            self.assertEqual(a['actor_updates'],sum(u['actor_updates'] for u in a['updates']))
            self.assertEqual(a['evaluation_interactions'],sum(u['interactions'] for u in a['evaluations']))
            with self.assertRaises(FileExistsError):train(cfg,Path(tmp)/'a')
    def test_bad_configuration(self):
        for values in ({'epochs':0},{'budget':0},{'clip_range':1.},{'gamma':float('nan')},{'actor_lr':0.}):
            with self.assertRaises(ValueError):PPOConfig(**values).validate()

if __name__=='__main__':unittest.main()
