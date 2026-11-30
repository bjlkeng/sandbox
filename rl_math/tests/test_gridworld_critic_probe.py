"""Paired critic probes, an independent expectation oracle, and raw replay."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from algorithms.advantages import gae_advantages, n_step_advantages
from gridworld.baselines import fit_monte_carlo_baseline
from gridworld.critic_probe import (CRITICS, expected_gradients, main, plot_experiment,
                                    run_experiment, save_experiment, summarize_experiment)
from gridworld.gradient_probe import advantage_name, collect_gradient_batches
from gridworld.gradients import differentiate_policy
from gridworld.model import Action, Gridworld, State
from test_algorithms_actor_critic import paths, worked_policy
from test_gridworld_gradient_probe import fixture


class CriticProbeTests(unittest.TestCase):
    def test_collector_pairs_methods_and_preserves_existing_estimates_and_fit(self):
        world, policy, baseline = fixture()
        table = {s: 3.+s.remaining for s in policy.logits}
        parameters = tuple(policy.logits.values())
        originals = [p.detach().clone() for p in parameters]
        for p in parameters:
            p.grad = torch.full_like(p, 7.)
        frozen = (dict(baseline.values), dict(baseline.counts))
        args = dict(batch_seeds=[[10,11,12],[13,14,15]], baseline=baseline, gamma=.5,
                    reward_noise_std=2., imperfect_critic=table)
        old = collect_gradient_batches(world, policy, **args)
        new = collect_gradient_batches(world, policy, **args, gae_lambdas=(0.,.4,1.), n_steps=(1,2,4))
        for name, estimates in old['batch_estimates'].items():
            self.assertEqual(new['batch_estimates'][name], estimates)
        for critic, control in (('exact','exact_v'),('learned','learned_mc'),('imperfect','imperfect_v')):
            estimates = new['batch_estimates']
            np.testing.assert_allclose(estimates[advantage_name('gae',critic,1.)], estimates[control], atol=1e-13)
            np.testing.assert_allclose(estimates[advantage_name('n_step',critic,4)], estimates[control], atol=1e-13)
            np.testing.assert_allclose(estimates[advantage_name('n_step',critic,1)],
                                       estimates[advantage_name('gae',critic,0.)], atol=1e-13)
            if critic != 'learned':
                np.testing.assert_allclose(estimates[advantage_name('gae',critic,0.)],
                                           estimates['td_'+critic], atol=1e-13)
        self.assertEqual(old['sampling'],new['sampling'])
        self.assertEqual(frozen,(dict(baseline.values),dict(baseline.counts)))
        self.assertEqual(table,{s:3.+s.remaining for s in policy.logits})
        for p, original in zip(parameters,originals):
            torch.testing.assert_close(p,original,rtol=0,atol=0)
            torch.testing.assert_close(p.grad,torch.full_like(p,7.),rtol=0,atol=0)

    def test_model_expectations_match_complete_path_scores_with_slip_and_early_goals(self):
        for layout, slip in ((('SHG',),0.),(('SG',),.3)):
            world = Gridworld(layout=layout,horizon=3,slip=slip)
            policy = worked_policy(world)
            states = tuple(policy.logits)
            tables = {'fixed': {s: .7+s.remaining+2*s.cell[1] for s in states}}
            lambdas,n_steps = (0.,.4,1.),(1,2,4)
            for gamma in (0.,.5,1.):
                oracle = expected_gradients(world,policy,tables,gamma=gamma,lambdas=lambdas,n_steps=n_steps)
                expected = {name:np.zeros((len(states),4)) for name in oracle}
                total_probability=0.
                for probability,episode in paths(world,policy):
                    total_probability+=probability
                    current=torch.tensor([tables['fixed'][s.state] for s in episode.steps],dtype=torch.float64)
                    future=torch.tensor([0. if s.terminated else tables['fixed'][s.next_state]
                                         for s in episode.steps],dtype=torch.float64)
                    args=(episode.rewards(),current,future,[s.terminated for s in episode.steps],
                          [False]*len(episode.steps),gamma)
                    for kind, settings in (('gae',lambdas),('n_step',n_steps)):
                        for value in settings:
                            advantage=(gae_advantages(*args,lambda_=value) if kind=='gae' else
                                       n_step_advantages(*args,n=value)).numpy()
                            name=advantage_name(kind,'fixed',value)
                            for step, signal in zip(episode.steps,advantage):
                                score=np.eye(4)[tuple(Action).index(step.action)] - policy.probabilities(step.state).detach().numpy()
                                expected[name][states.index(step.state)]+=probability*gamma**step.t*signal*score
                self.assertAlmostEqual(total_probability,1.)
                for name in oracle:
                    np.testing.assert_allclose(oracle[name],expected[name].ravel(),rtol=1e-12,atol=1e-13)

    def test_pilot_budget_critics_and_exact_conditional_bias(self):
        with patch('gridworld.critic_probe.fit_monte_carlo_baseline',wraps=fit_monte_carlo_baseline) as fit:
            raw=run_experiment(device='cpu',pilot=True)
        self.assertEqual(fit.call_count,1)
        self.assertEqual(raw['budget']['probe_episodes'],32)
        self.assertEqual(raw['budget']['training_episodes'],32)
        run=raw['run']
        seeds=[s for b in run['sampling']['batch_seeds'] for s in b]
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertTrue(set(seeds).isdisjoint(raw['settings']['training_seeds']))
        self.assertTrue(set(seeds).isdisjoint(range(200000,201024)))
        self.assertTrue(all(len(b)==4 for b in run['sampling']['batch_seeds']))
        self.assertEqual(raw['budget']['probe_transitions'],sum(run['sampling']['transitions_per_batch']))
        self.assertEqual(raw['budget']['training_transitions'],sum(run['baselines']['learned_mc']['counts']))
        self.assertEqual(len(run['batch_estimates']),22)
        for vectors in run['batch_estimates'].values():self.assertEqual(np.shape(vectors),(8,24))
        states=[State(tuple(s['cell']),s['remaining']) for s in run['policy']['rows']]
        error=np.array(run['advantage_critics']['imperfect']['values'])-run['advantage_critics']['exact']['values']
        expected=np.zeros(len(states));expected[states.index(State((0,1),2))]=4.
        np.testing.assert_allclose(error,expected,atol=1e-14)
        reference=np.asarray(run['exact_gradient'])
        row=states.index(State((0,0),3))
        for name, spec in run['advantage_methods'].items():
            bias=np.asarray(raw['expected_gradients'][name])-reference
            if spec['critic']=='exact' or spec.get('lambda')==1. or (spec['critic']=='imperfect' and spec['kind']=='n_step'):
                np.testing.assert_allclose(bias,0.,atol=1e-13)
            if spec['critic']=='imperfect' and spec['kind']=='gae':
                target=np.zeros((len(states),4));target[row]=(1-spec['lambda'])*np.array([-.04,.32,-.12,-.16])
                np.testing.assert_allclose(bias,target.ravel(),atol=1e-13)
        self.assertTrue(any(abs(v)>1e-6 for v in np.asarray(raw['expected_gradients']['gae_learned_0'])-reference))

    def test_invalid_estimator_settings_rejected_before_sampling(self):
        world,policy,baseline=fixture()
        for extras in (dict(gae_lambdas=[-.1]),dict(gae_lambdas=[1.1]),dict(gae_lambdas=[np.nan]),
                       dict(gae_lambdas=[.5,.5]),dict(n_steps=[0]),dict(n_steps=[True]),
                       dict(n_steps=[1.5]),dict(n_steps=[2,2])):
            with patch('gridworld.gradient_probe.sample_episode',side_effect=AssertionError),self.assertRaises(ValueError):
                collect_gradient_batches(world,policy,batch_seeds=[[0],[1]],baseline=baseline,
                                         gamma=.5,reward_noise_std=2.,**extras)

    def test_raw_replay_and_figure_use_saved_statistics(self):
        raw=run_experiment(device='cpu',pilot=True)
        with tempfile.TemporaryDirectory() as tmp:
            first,replay=Path(tmp)/'run',Path(tmp)/'replay'
            save_experiment(raw,first)
            with patch('gridworld.critic_probe.run_experiment',side_effect=AssertionError), \
                 patch('gridworld.critic_probe.collect_gradient_batches',side_effect=AssertionError), \
                 patch('gridworld.critic_probe.fit_monte_carlo_baseline',side_effect=AssertionError), \
                 patch('gridworld.critic_probe.expected_gradients',side_effect=AssertionError):
                with redirect_stdout(StringIO()):main(['report',str(first/'probe.json'),'--output-dir',str(replay)])
            for name in ('summary.json','metrics.png'):
                self.assertEqual((first/name).read_bytes(),(replay/name).read_bytes())
            original=(first/'probe.json').read_bytes()
            with self.assertRaises(FileExistsError):save_experiment(raw,first)
            self.assertEqual((first/'probe.json').read_bytes(),original)
            with redirect_stdout(StringIO()),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                main(['run','--output-dir',str(first),'--device','cpu'])
        summary=summarize_experiment(raw)
        fig=plot_experiment(summary)
        try:
            self.assertEqual(len(fig.axes),9)
            coord=summary['bias_coordinate']['index']
            expected=[summary['comparison']['estimators'][advantage_name('gae','exact',x)]['metrics']['empirical_bias'][coord]
                      for x in summary['settings']['lambdas']]
            np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(),expected)
        finally:plt.close(fig)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA device/driver unavailable')
    def test_cuda_pilot_matches_cpu(self):
        cpu=run_experiment(device='cpu',pilot=True)
        gpu=run_experiment(device='cuda',pilot=True)
        self.assertTrue(gpu['run']['device'].startswith('cuda'))
        for name, vectors in cpu['run']['batch_estimates'].items():
            np.testing.assert_allclose(vectors,gpu['run']['batch_estimates'][name],atol=1e-13)
        for name, gradient in cpu['expected_gradients'].items():
            np.testing.assert_allclose(gradient,gpu['expected_gradients'][name],atol=1e-13)


if __name__=='__main__':unittest.main()
