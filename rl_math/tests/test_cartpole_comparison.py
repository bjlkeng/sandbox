from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
from cartpole.train import TrainConfig
from cartpole.comparison import summarize,write_report

class ComparisonTests(unittest.TestCase):
    def fixture(self,root):
        common=asdict(TrainConfig(budget=20,device='cpu',eval_interval=10,eval_episodes=2))
        protocol={'methods':['full_return','gae'],'seeds':[0,1],'common_config':common}
        (root/'protocol.json').write_text(json.dumps(protocol))
        index=[]
        for mode in protocol['methods']:
            for seed in protocol['seeds']:
                path=root/mode/f'seed{seed}';path.mkdir(parents=True)
                raw={'config':common|{'mode':mode,'seed':seed},'train_interactions':20,
                     'evaluations':[{'train_interactions':t,'mean_return':v} for t,v in ((0,5),(10,10+seed*5),(20,20))],
                     'updates':[{'train_interactions':5,'gradient_norm':float(seed)}],
                     'actor_updates':1,'critic_updates':5,'evaluation_interactions':50,'unupdated_transitions':3,
                     'runtime_seconds':{'total':1.,'evaluation':.1},'versions':{'test':'fixture'},
                     'architecture':{'hidden_sizes':[64,64]}}
                (path/'metrics.json').write_text(json.dumps(raw));index.append({'mode':mode,'seed':seed})
        (root/'index.json').write_text(json.dumps({'runs':index,'workers':1,'wall_seconds':4.}))
    def test_saved_metrics_summary_and_replay_without_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            with patch('cartpole.comparison.train',side_effect=AssertionError):
                summary=summarize(root)
                self.assertEqual(summary['methods']['gae']['mean'],[5.,12.5,20.])
                self.assertIsNone(summary['methods']['gae']['gradient_norms'][1]['median'])
                a,b=root/'a',root/'b';write_report(summary,a);write_report(summarize(root),b)
            for name in ('summary.json','learning.png','gradient_norms.png','seeds.png'):
                self.assertEqual((a/name).read_bytes(),(b/name).read_bytes())
            with self.assertRaises(FileExistsError):write_report(summary,a)
    def test_protocol_mismatch_and_incomplete_runs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            p=root/'gae/seed0/metrics.json';raw=json.loads(p.read_text());raw['train_interactions']=19;p.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):summarize(root)
            (root/'index.json').write_text('{"runs":[]}')
            with self.assertRaises(ValueError):summarize(root)

if __name__=='__main__':unittest.main()
