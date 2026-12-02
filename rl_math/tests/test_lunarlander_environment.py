import importlib.util
import unittest
import numpy as np
import torch
from lunarlander.environment import classify_outcome, make_env
from lunarlander.evaluation import evaluate
from common.networks import CategoricalMLPPolicy


class EndingTests(unittest.TestCase):
    def test_events_not_reward_and_termination_precedence(self):
        def outcome(**kw):
            return classify_outcome(**(dict(terminated=True, truncated=False, body_contact=False,
                                             outside=False, asleep=False) | kw))
        self.assertEqual(outcome(body_contact=True, asleep=True), 'crash')
        self.assertEqual(outcome(outside=True), 'out_of_bounds')
        self.assertEqual(outcome(asleep=True, truncated=True), 'landed')
        self.assertEqual(outcome(), 'other_termination')
        self.assertEqual(outcome(terminated=False, truncated=True), 'timeout')
        self.assertIsNone(outcome(terminated=False))


@unittest.skipUnless(importlib.util.find_spec('Box2D'), 'install the lander extra')
class LanderEnvironmentTests(unittest.TestCase):
    def test_seeded_steps_and_external_cap(self):
        with make_env(cap=2) as first, make_env(cap=2) as second:
            np.testing.assert_array_equal(first.reset(seed=123)[0], second.reset(seed=123)[0])
            self.assertEqual(first.observation_space.shape, (8,))
            self.assertEqual(first.action_space.n, 4)
            self.assertEqual(first.unwrapped.gravity, -10)
            self.assertFalse(first.unwrapped.enable_wind)
            for action in (0, 2):
                a, b = first.step(action), second.step(action)
                np.testing.assert_array_equal(a[0], b[0]); self.assertEqual(a[1:], b[1:])
            self.assertFalse(a[2]); self.assertTrue(a[3]); self.assertEqual(a[4]['outcome'], 'timeout')
        with make_env(training=True, cap=2) as env:
            env.reset(seed=123)
            for _ in range(3):
                self.assertFalse(env.step(0)[3])

    def test_replay_does_not_consume_torch_rng_or_change_policy(self):
        torch.manual_seed(31)
        policy = CategoricalMLPPolicy(8, 4, device='cpu')
        state = torch.random.get_rng_state().clone()
        weights = {k:v.clone() for k,v in policy.state_dict().items()}
        a = evaluate(policy, [10, 11], cap=15)
        b = evaluate(policy, [10], cap=15)
        self.assertEqual(a['returns'][0], b['returns'][0])
        self.assertEqual(a['lengths'][0], b['lengths'][0])
        self.assertEqual(a['outcomes'], ['timeout', 'timeout'])
        self.assertEqual(sum(a['rates'].values()), 1)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(v,weights[k]) for k,v in policy.state_dict().items()))

    def test_actual_body_collision_and_heuristic_rest(self):
        from gymnasium.envs.box2d.lunar_lander import heuristic
        observed = []
        for controller in (lambda env, obs: 0, heuristic):
            with make_env(cap=1000) as env:
                obs, _ = env.reset(seed=0)
                for _ in range(1000):
                    obs, _, term, trunc, info = env.step(controller(env.unwrapped, obs))
                    if term or trunc:
                        observed.append(info['outcome']); break
        self.assertEqual(observed, ['crash', 'landed'])
