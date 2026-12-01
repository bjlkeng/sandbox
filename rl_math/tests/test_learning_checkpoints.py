from contextlib import redirect_stdout
from io import StringIO
import tempfile
from pathlib import Path
import unittest
import torch
from cartpole.train import TrainConfig,train

class CheckpointTests(unittest.TestCase):
    def test_snapshots_do_not_change_training_or_configuration(self):
        cfg=TrainConfig(mode='baseline',seed=13,budget=100,device='cpu',episodes_per_batch=2,eval_interval=50,eval_episodes=1)
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            a=Path(tmp)/'a';b=Path(tmp)/'b'
            x=train(cfg,a);y=train(cfg,b,save_evaluation_checkpoints=True)
            self.assertEqual(x['config'],y['config']);self.assertEqual(x['updates'],y['updates']);self.assertEqual(x['evaluations'],y['evaluations'])
            self.assertEqual([c['train_interactions'] for c in y['checkpoints']],[0,50,100])
            for c in y['checkpoints']:
                p=torch.load(b/c['path'],weights_only=True)
                self.assertEqual(p['train_interactions'],c['train_interactions'])
            aa=torch.load(a/'final.pt',weights_only=True);bb=torch.load(b/'final.pt',weights_only=True)
            for k in aa['actor']:torch.testing.assert_close(aa['actor'][k],bb['actor'][k],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
