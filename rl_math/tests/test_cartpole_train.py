from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
import torch
from cartpole.train import TrainConfig,train,main

class TrainTests(unittest.TestCase):
    def test_cpu_rerun_config_counts_pending_and_checkpoints(self):
        cfg=TrainConfig(mode='baseline',seed=11,budget=300,device='cpu',episodes_per_batch=2,eval_interval=150,eval_episodes=2)
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            one=Path(tmp)/'one';two=Path(tmp)/'two'
            a=train(cfg,one)
            b=train(TrainConfig(**json.loads((one/'config.json').read_text())),two)
            self.assertEqual(a['train_interactions'],300);self.assertGreater(a['actor_updates'],0)
            self.assertEqual([e['train_interactions'] for e in a['evaluations']],[0,150,300])
            self.assertEqual(a['evaluation_interactions'],sum(e['interactions'] for e in a['evaluations']))
            for x,y in zip(a['updates'],b['updates']):self.assertEqual(x,y)
            self.assertEqual(a['evaluations'],b['evaluations'])
            pending=json.loads((one/'pending.json').read_text())
            count=sum(map(len,pending['complete_episodes']))+len(pending['unfinished_episode'])
            self.assertEqual(count,a['unupdated_transitions'])
            used=sum(sum(m['episode_lengths']) for m in a['updates'])
            self.assertEqual(used+count,300)
            checkpoint=torch.load(one/'final.pt',weights_only=True)
            self.assertEqual(checkpoint['train_interactions'],300)
            with self.assertRaises(FileExistsError):train(cfg,one)
            main(['show',str(one)])
    def test_bad_configuration(self):
        for kw in ({'budget':0},{'gamma':float('nan')},{'mode':'unknown'},{'actor_lr':-1.}):
            with self.assertRaises(ValueError):TrainConfig(**kw).validate()

if __name__=='__main__':unittest.main()
