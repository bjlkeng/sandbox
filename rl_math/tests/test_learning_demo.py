from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from cartpole.learning_demo import freeze_protocol,summarize,report

class LearningDemoTests(unittest.TestCase):
    def fixture(self,root):
        pilot=root/'pilot.json'
        pilot.write_text(json.dumps(dict(pilots=[dict(config=dict(actor_lr=.0003),evaluations=[dict(mean_return=10.)]),dict(config=dict(actor_lr=.001),evaluations=[dict(mean_return=20.)])])))
        protocol=freeze_protocol(pilot,root/'protocol.json')
        index=[]
        for mode in protocol['methods']:
            for seed in protocol['seeds']:
                cfg=(protocol['ppo_config'] if mode=='ppo' else protocol['configs'][mode])|{'seed':seed}
                path=root/mode/f'seed{seed}';path.mkdir(parents=True)
                raw=dict(config=cfg,train_interactions=30000,
                    evaluations=[dict(train_interactions=t,mean_return=10.+seed+t/1000) for t in protocol['checkpoints']],
                    actor_updates=3,critic_updates=4,updates=[dict(train_interactions=t,approx_kl=.01,clip_fraction=.1,entropy=.5,actor_updates=4) for t in (10000,20000,30000)],evaluation_interactions=200,
                    unupdated_transitions=0,runtime_seconds=dict(total=1.,evaluation=.1),versions=dict(fixture=True))
                (path/'metrics.json').write_text(json.dumps(raw));index.append(dict(mode=mode,seed=seed))
        (root/'index.json').write_text(json.dumps(dict(runs=index,wall_seconds=7.)))
        return protocol
    def test_frozen_protocol_raw_only_report_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=self.fixture(root)
            self.assertEqual(p['ppo_config']['actor_lr'],.001)
            with self.assertRaises(FileExistsError):freeze_protocol(root/'pilot.json',root/'protocol.json')
            s=report(root,root/'a');report(root,root/'b')
            self.assertEqual(s['methods']['ppo']['mean'][0],11.)
            self.assertEqual(s['methods']['ppo']['seed_standard_deviation'][0],1.)
            for name in ('summary.json','learning.png','seeds.png','ppo_training_diagnostics.png'):
                self.assertEqual((root/'a'/name).read_bytes(),(root/'b'/name).read_bytes())
    def test_incomplete_and_changed_configuration_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            path=root/'ppo/seed0/metrics.json';r=json.loads(path.read_text());r['config']['actor_lr']=.9;path.write_text(json.dumps(r))
            with self.assertRaises(ValueError):summarize(root)
            (root/'index.json').write_text('{"runs":[]}')
            with self.assertRaises(ValueError):summarize(root)

if __name__=='__main__':unittest.main()
