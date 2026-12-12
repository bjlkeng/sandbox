from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from recordings import export_gif, load_recording, save_recording
from recordings.core import record_bytes
from recordings.gridworld import capture_gridworld, occupancy, render_episode, export_aggregate
from recordings.progress import aligned_snapshots, distribution, export_progress
from test_recordings_core import fixture


class East:
    def probabilities(self,state):return torch.tensor([0.,1.,0.,0.],dtype=torch.float64)


def synthetic(method,stage):
    r=fixture();e=r.episodes[0]
    states=tuple({'observation':[0.,0.,i*.01,i*.02]} for i in range(e.length+1))
    metadata=r.metadata|dict(environment='CartPole-v1',algorithm=method,label='Synthetic test '+method,
        snapshot_kind='checkpoint',checkpoint=f'test{stage}.pt',training_seed=0,train_interactions=stage,
        selection='Synthetic validation only; not experiment results')
    return replace(r,metadata=metadata,episodes=(replace(e,states=states),))


class OverlayTests(unittest.TestCase):
    def test_gridworld_values_and_counts_use_exact_remaining_horizon(self):
        from gridworld.model import Gridworld
        world=Gridworld(layout=('SHG',),horizon=3,slip=0.)
        record=capture_gridworld(world,East(),seeds=[0,1,2],gamma=.5,remaining=1)
        self.assertAlmostEqual(record.overlays['exact_start_return'],-1.5)
        self.assertAlmostEqual(record.overlays['values'][0][0],-6.)
        self.assertEqual([e.length for e in record.episodes],[2,2,2])
        self.assertEqual(occupancy(record)['counts'],[[0,0,3]])
        ended=occupancy(record,remaining=0)
        self.assertEqual(ended['ended_before'],3)
        self.assertEqual(np.sum(ended['fraction']),0.)
        self.assertEqual(record.metadata['snapshot_kind'],'frozen_policy')
        self.assertIsNone(record.metadata['train_interactions'])

    def test_capture_detaches_policy_and_saved_overlay_replay_needs_no_model(self):
        from gridworld.model import Gridworld
        from gridworld.figures import safe_route_policy
        world=Gridworld(horizon=4);policy=safe_route_policy(world,device='cpu')
        record=capture_gridworld(world,policy,seeds=[2,3,4],remaining=2)
        before=record_bytes(record)
        with torch.no_grad():
            for row in policy.logits.values():row.zero_()
        self.assertEqual(record_bytes(record),before)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_recording(record,root/'snapshot.json');saved=load_recording(root/'snapshot.json')
            with patch('gridworld.values.evaluate_policy',side_effect=AssertionError('no evaluation')):
                image=render_episode(saved,0,0,(320,240));self.assertEqual(image.size,(320,240))
                export_gif(saved,render_episode,root/'episode.gif',width=320,height=240,stride=1)
                a=export_aggregate(saved,root/'a/aggregate.gif',counts=[1,3],frame_ms=300)
                export_aggregate(saved,root/'b/aggregate.gif',counts=[1,3],frame_ms=300)
            self.assertEqual(a['clock'],'evaluation_episodes')
            self.assertEqual(a['encoded_duration_ms'],600)
            self.assertEqual((root/'a/aggregate.gif').read_bytes(),(root/'b/aggregate.gif').read_bytes())

    def test_alignment_rejects_missing_stages_mixed_seeds_and_fixture_training(self):
        a=[synthetic('a',0),synthetic('a',100)];b=[synthetic('b',0),synthetic('b',100)]
        self.assertEqual(aligned_snapshots({'a':a,'b':b})[0],[0,100])
        with self.assertRaises(ValueError):aligned_snapshots({'a':a,'b':b[:1]})
        with self.assertRaises(ValueError):aligned_snapshots({'a':a+a[:1]})
        bad=replace(b[1],metadata=b[1].metadata|{'training_seed':1})
        with self.assertRaises(ValueError):aligned_snapshots({'a':a,'b':[b[0],bad]})
        with self.assertRaisesRegex(ValueError,'checkpoint'):aligned_snapshots({'fixed':[fixture()]})

    def test_physical_occupancy_pools_decision_states_not_averaged_positions(self):
        r=synthetic('a',0);e=r.episodes[0]
        states=tuple([*e.states[:-1],{'observation':[0.,0.,99999.,99999.]}])
        second=replace(e,seed=14,states=e.states[:3],actions=e.actions[:2],rewards=e.rewards[:2])
        r=replace(r,episodes=(replace(e,states=states),second))
        d=distribution(r,bins=4)
        self.assertEqual(d['denominator'],7)
        self.assertAlmostEqual(np.sum(d['matrix']),1.)
        self.assertLess(d['bounds'][0][1],1.)
        with self.assertRaises(ValueError):distribution(r,bounds=[[0.,.001],[0.,.001]])

    def test_checkpoint_gif_uses_training_clock_and_records_genuine_stage_list(self):
        groups={m:[synthetic(m,0),synthetic(m,100)] for m in ('a','b')}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=export_progress(groups,root/'a/progress.gif',width=640,height=420,frame_ms=300,bins=4)
            export_progress(groups,root/'b/progress.gif',width=640,height=420,frame_ms=300,bins=4)
            self.assertEqual(a['stages'],[0,100]);self.assertEqual(a['clock'],'training_interactions')
            self.assertEqual(a['encoded_duration_ms'],600)
            self.assertEqual((root/'a/progress.gif').read_bytes(),(root/'b/progress.gif').read_bytes())


if __name__=='__main__':unittest.main()
