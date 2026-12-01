"""Checkpoint-only visualizations and recordings must preserve evaluation draws."""
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from cartpole.evaluation import evaluate
from cartpole.train import TrainConfig, save_checkpoint
from cartpole.visuals import load_actor, policy_grid, record_actor
from common.networks import CategoricalMLPPolicy, ValueMLP


class VisualTests(unittest.TestCase):
    def test_checkpoint_grid_has_declared_inputs_and_probability(self):
        actor = CategoricalMLPPolicy(4, 2, device='cpu')
        critic = ValueMLP(4, device='cpu')
        with torch.no_grad():
            for parameter in actor.parameters():
                parameter.zero_()
            actor.network[-1].bias[1] = np.log(3.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'checkpoint.pt'
            cfg = TrainConfig(device='cpu')
            save_checkpoint(path, actor, critic, cfg, 123)
            loaded, checkpoint = load_actor(path, 'cpu')
            self.assertEqual(checkpoint['train_interactions'], 123)
            self.assertEqual(checkpoint['config'], asdict(cfg))
            angles, velocities, probability = policy_grid(loaded, resolution=5)
            np.testing.assert_allclose(angles[[0, -1]], [-.209, .209])
            np.testing.assert_allclose(velocities[[0, -1]], [-2., 2.])
            np.testing.assert_allclose(probability, np.full((5, 5), .75))
            for name, parameter in actor.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[name], parameter)
            with self.assertRaises(ValueError):
                policy_grid(loaded, resolution=1)

    def test_rendering_replays_evaluation_actions_and_retains_failures(self):
        torch.manual_seed(23)
        actor = CategoricalMLPPolicy(4, 2, device='cpu')
        seeds = [2000000000, 2000000001]
        expected = evaluate(actor, seeds, action_seed=91)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = record_actor(actor, root/'example', seeds, action_seed=91)
            self.assertEqual([r['return'] for r in records], expected['returns'])
            self.assertEqual([r['length'] for r in records], expected['lengths'])
            self.assertTrue(any(r['terminated'] for r in records))
            for record in records:
                with Image.open(root/record['file']) as gif:
                    self.assertEqual(gif.size, (480, 320))
                    self.assertGreater(gif.n_frames, 1)
                    self.assertEqual(gif.info['duration'], 80)
                self.assertTrue((root/record['file'].replace('.gif', '-last.png')).is_file())


if __name__ == '__main__':
    unittest.main()
