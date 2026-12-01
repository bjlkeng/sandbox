from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
import torch
from cartpole.evaluation import evaluate
from cartpole.learning_explorer import collect
from cartpole.train import TrainConfig,save_checkpoint
from common.networks import CategoricalMLPPolicy,ValueMLP

class LearningExplorerTests(unittest.TestCase):
    def test_real_stages_match_evaluation_and_missing_history_rejected(self):
        torch.manual_seed(9)
        actor=CategoricalMLPPolicy(4,2,device='cpu');critic=ValueMLP(4,device='cpu')
        evaluation=evaluate(actor,[2000000000,2000000001],action_seed=900000000)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            protocol=dict(methods=['td','ppo'],seeds=[0],checkpoints=[0,5],selection='fixed',scope='test')
            (root/'protocol.json').write_text(json.dumps(protocol))
            for mode in protocol['methods']:
                path=root/mode/'seed0';path.mkdir(parents=True)
                cfg=TrainConfig(device='cpu')
                snapshots=[];evaluations=[]
                for stage in protocol['checkpoints']:
                    name=f'step{stage}.pt';save_checkpoint(path/name,actor,critic,cfg,stage)
                    snapshots.append(dict(train_interactions=stage,path=name,actor_updates=stage,cycles=stage))
                    evaluations.append(evaluation|dict(train_interactions=stage))
                (path/'metrics.json').write_text(json.dumps(dict(config=asdict(cfg),checkpoints=snapshots,evaluations=evaluations)))
            data=collect(root,'cpu')
            self.assertEqual(data['stages'],[0,5]);self.assertEqual(len(data['methods']),2)
            for stages in data['traces']['ppo'].values():
                self.assertEqual(set(stages),{'0','5'})
                self.assertEqual([t['return_'] for t in stages['5']],evaluation['returns'])
                self.assertTrue(all(t['saved_evaluation_matches'] for t in stages['5']))
                self.assertEqual(stages['5'][0]['actor_updates'],5)
            path=root/'td/seed0/metrics.json';raw=json.loads(path.read_text());raw['checkpoints'].pop();path.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):collect(root,'cpu')

if __name__=='__main__':unittest.main()
