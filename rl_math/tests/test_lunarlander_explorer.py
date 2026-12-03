import importlib.util
import unittest
import torch
from common.networks import CategoricalMLPPolicy
from lunarlander.evaluation import evaluate
from lunarlander.explorer import capture_actor


@unittest.skipUnless(importlib.util.find_spec('Box2D'),'install the lander extra')
class CaptureTests(unittest.TestCase):
    def test_observer_preserves_all_evaluations_and_records_real_geometry(self):
        torch.manual_seed(789)
        policy=CategoricalMLPPolicy(8,4,device='cpu')
        expected=evaluate(policy,[51,52,53],cap=12)
        rng=torch.random.get_rng_state().clone()
        traces,interactions=capture_actor(policy,expected)
        self.assertEqual(len(traces),2)
        self.assertEqual(interactions,36)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        for trace in traces:
            self.assertTrue(trace['saved_evaluation_matches'])
            self.assertEqual(trace['length'],12)
            self.assertEqual(len(trace['poses']),13)
            self.assertTrue(all(len(pose)==9 for pose in trace['poses']))
            self.assertEqual(trace['cumulative_rewards'][-1],trace['return_'])
            self.assertEqual(len(trace['vertices']),3)
            self.assertEqual(trace['outcome'],'timeout')
            self.assertNotEqual(trace['poses'][0],trace['poses'][-1])
