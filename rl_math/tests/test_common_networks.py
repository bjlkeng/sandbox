"""Neural categorical probabilities, scalar values, and separate actor/critic graphs."""

import unittest

import numpy as np
import torch
from torch import nn

from common.networks import CategoricalMLPPolicy, ValueMLP
from common.policy import Policy


def tiny_models(device='cpu'):
    actor=CategoricalMLPPolicy(4,2,hidden_sizes=(2,),device=device,dtype=torch.float64)
    value=ValueMLP(4,hidden_sizes=(2,),device=device,dtype=torch.float64)
    with torch.no_grad():
        for model in (actor,value):
            model.network[0].weight.copy_(torch.tensor([[0.,0.,1.,0.],[0.,0.,0.,1.]],device=device))
            model.network[0].bias.zero_()
        actor.network[-1].weight.copy_(torch.eye(2,device=device))
        actor.network[-1].bias.copy_(torch.tensor([0.,np.log(3.)],device=device,dtype=torch.float64))
        value.network[-1].weight.copy_(torch.tensor([[2.,-1.]],device=device))
        value.network[-1].bias.zero_()
    return actor,value


class NetworkTests(unittest.TestCase):
    def test_default_architecture_and_batch_shapes(self):
        actor=CategoricalMLPPolicy(4,2,device='cpu')
        value=ValueMLP(4,device='cpu')
        self.assertIsInstance(actor,Policy)
        self.assertEqual([(m.in_features,m.out_features) for m in actor.network if isinstance(m,nn.Linear)],
                         [(4,64),(64,64),(64,2)])
        self.assertEqual([(m.in_features,m.out_features) for m in value.network if isinstance(m,nn.Linear)],
                         [(4,64),(64,64),(64,1)])
        self.assertEqual(sum(p.numel() for p in actor.parameters()),4610)
        self.assertEqual(sum(p.numel() for p in value.parameters()),4545)
        for shape in ((4,),(1,4),(7,4),(2,3,4)):
            x=torch.zeros(shape)
            self.assertEqual(actor(x).shape,shape[:-1]+(2,))
            self.assertEqual(value(x).shape,shape[:-1])
            torch.testing.assert_close(actor.probabilities(x).sum(-1),torch.ones(shape[:-1]))
            self.assertEqual(actor.distribution(x).entropy().shape,shape[:-1])
        for p in (*actor.parameters(),*value.parameters()):self.assertEqual(p.dtype,torch.float32)

    def test_hand_logits_probabilities_selected_log_prob_and_entropy(self):
        actor,value=tiny_models()
        x=torch.zeros(4,dtype=torch.float64)
        distribution=actor.distribution(x)
        torch.testing.assert_close(actor(x),x.new_tensor([0.,np.log(3.)]),rtol=1e-12,atol=1e-14)
        torch.testing.assert_close(actor.probabilities(x),x.new_tensor([.25,.75]),rtol=1e-12,atol=1e-14)
        torch.testing.assert_close(actor.log_probabilities(x),x.new_tensor(np.log([.25,.75])),rtol=1e-12,atol=1e-14)
        for action in (0,1):
            torch.testing.assert_close(distribution.log_prob(torch.tensor(action)),actor.log_probabilities(x)[action])
        self.assertAlmostEqual(distribution.entropy().item(),-np.dot([.25,.75],np.log([.25,.75])))
        self.assertEqual(value(x).item(),0.)
        # One nonzero four-coordinate observation through explicitly supplied tanh layers.
        x=x.new_tensor([.02,-.01,.04,.03]);hidden=np.tanh([.04,.03])
        logits=hidden+np.array([0.,np.log(3.)]);prob=np.exp(logits)/np.exp(logits).sum()
        torch.testing.assert_close(actor(x),x.new_tensor(logits),rtol=1e-12,atol=1e-14)
        torch.testing.assert_close(actor.probabilities(x),x.new_tensor(prob),rtol=1e-12,atol=1e-14)
        self.assertAlmostEqual(value(x).item(),2*hidden[0]-hidden[1])

    def test_value_is_unbounded_and_configuration_is_generic(self):
        actor=CategoricalMLPPolicy(8,4,hidden_sizes=(3,5),device='cpu')
        value=ValueMLP(8,hidden_sizes=(),device='cpu')
        self.assertEqual(actor(torch.zeros(2,8)).shape,(2,4))
        with torch.no_grad():
            value.network[0].weight.zero_()
            value.network[0].bias.fill_(-12.)
        torch.testing.assert_close(value(torch.zeros(2,8)),torch.full((2,),-12.))
        with torch.no_grad():value.network[0].bias.fill_(25.)
        self.assertEqual(value(torch.zeros(8)).item(),25.)

    def test_actor_and_value_parameters_and_backward_paths_are_separate(self):
        actor,value=tiny_models()
        self.assertTrue(set(map(id,actor.parameters())).isdisjoint(map(id,value.parameters())))
        self.assertTrue({p.data_ptr() for p in actor.parameters()}.isdisjoint(p.data_ptr() for p in value.parameters()))
        snapshots=[p.detach().clone() for p in (*actor.parameters(),*value.parameters())]
        x=torch.zeros(4,dtype=torch.float64)
        actor.distribution(x).log_prob(torch.tensor(1)).backward()
        torch.testing.assert_close(actor.network[-1].bias.grad,x.new_tensor([-.25,.25]),rtol=1e-12,atol=1e-14)
        self.assertTrue(all(p.grad is None for p in value.parameters()))
        actor_grad=[p.grad.clone() for p in actor.parameters()]
        value(x).backward()
        for p,g in zip(actor.parameters(),actor_grad):torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
        self.assertEqual(value.network[-1].bias.grad.item(),1.)
        for p,before in zip((*actor.parameters(),*value.parameters()),snapshots):
            torch.testing.assert_close(p,before,rtol=0,atol=0)

    def test_sampling_is_explicit_seeded_and_score_graph_survives(self):
        actor,_=tiny_models()
        x=torch.zeros(5,4,dtype=torch.float64)
        distribution=actor.distribution(x)
        with torch.random.fork_rng():
            torch.manual_seed(71)
            before=torch.get_rng_state().clone()
            actor.probabilities(x);actor.log_probabilities(x);actor.distribution(x)
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            first=distribution.sample()
            torch.manual_seed(71)
            second=distribution.sample()
            self.assertTrue(torch.equal(first,second))
        self.assertEqual(first.shape,(5,))
        self.assertEqual(first.dtype,torch.int64)
        self.assertTrue(((first>=0)&(first<2)).all())
        self.assertFalse(first.requires_grad)
        logp=distribution.log_prob(first)
        torch.testing.assert_close(logp,actor.log_probabilities(x).gather(-1,first[:,None]).squeeze(-1))
        self.assertTrue(logp.requires_grad)
        gradients=torch.autograd.grad(logp.sum(),tuple(actor.parameters()))
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))

    def test_extreme_logits_remain_stable_and_to_updates_input_conversion(self):
        actor=CategoricalMLPPolicy(2,2,hidden_sizes=(),device='cpu').to(dtype=torch.float64)
        with torch.no_grad():
            actor.network[0].weight.zero_()
            actor.network[0].bias.copy_(torch.tensor([-1000.,1000.]))
        x=torch.zeros(2,dtype=torch.float32,requires_grad=True)
        logp=actor.log_probabilities(x)
        self.assertEqual(logp.dtype,torch.float64)
        torch.testing.assert_close(logp,logp.new_tensor([-2000.,0.]))
        self.assertTrue(torch.isfinite(actor.distribution(x).entropy()))
        # Input conversion must not sever a supplied differentiable observation.
        with torch.no_grad():actor.network[0].weight.copy_(torch.eye(2))
        gradient,=torch.autograd.grad(actor(x).sum(),(x,))
        torch.testing.assert_close(gradient,torch.ones_like(x))

    def test_invalid_configuration_observations_and_outputs(self):
        for shape in ((0,2),(True,2),(4,0),(4,False),(4,1.5)):
            with self.subTest(shape=shape),self.assertRaises(ValueError):
                CategoricalMLPPolicy(*shape,device='cpu')
        for hidden in ((0,),(-2,),(True,),(2.5,)):
            with self.assertRaises(ValueError):ValueMLP(4,hidden_sizes=hidden,device='cpu')
        with self.assertRaises(ValueError):ValueMLP(4,dtype=torch.int64,device='cpu')
        for model in (CategoricalMLPPolicy(4,2,device='cpu'),ValueMLP(4,device='cpu')):
            for x in (torch.tensor(1.),torch.zeros(3),torch.empty(0,4),torch.tensor([0.,0.,np.nan,0.]),
                      torch.tensor([0.,0.,np.inf,0.])):
                with self.assertRaises(ValueError):model(x)
            with torch.no_grad():model.network[-1].bias.fill_(np.inf)
            with self.assertRaises(ValueError):model(torch.zeros(4))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA device/driver unavailable')
    def test_cuda_outputs_and_gradients_match_cpu_and_default_uses_cuda(self):
        for dtype in (torch.float32,torch.float64):
            cpu_actor=CategoricalMLPPolicy(4,2,device='cpu',dtype=dtype)
            cpu_value=ValueMLP(4,device='cpu',dtype=dtype)
            gpu_actor=CategoricalMLPPolicy(4,2,device='cuda',dtype=dtype)
            gpu_value=ValueMLP(4,device='cuda',dtype=dtype)
            gpu_actor.load_state_dict(cpu_actor.state_dict());gpu_value.load_state_dict(cpu_value.state_dict())
            x=torch.tensor([[.02,-.01,.04,.03],[.1,.2,.3,.4]]) # Deliberately CPU float32.
            for cpu,gpu in ((cpu_actor,gpu_actor),(cpu_value,gpu_value)):
                a,b=cpu(x),gpu(x)
                self.assertEqual(b.device.type,'cuda');self.assertEqual(b.dtype,dtype)
                tol=1e-5 if dtype==torch.float32 else 1e-12
                torch.testing.assert_close(a,b.cpu(),rtol=tol,atol=tol)
                da=torch.autograd.grad(a.sum(),tuple(cpu.parameters()))
                db=torch.autograd.grad(b.sum(),tuple(gpu.parameters()))
                for c,g in zip(da,db):torch.testing.assert_close(c,g.cpu(),rtol=tol,atol=tol)
            distribution=gpu_actor.distribution(x)
            self.assertEqual(distribution.sample().device.type,'cuda')
            self.assertEqual(distribution.entropy().device.type,'cuda')
        self.assertTrue(all(p.device.type=='cuda' for p in CategoricalMLPPolicy(4,2).parameters()))
        self.assertTrue(all(p.device.type=='cuda' for p in ValueMLP(4).parameters()))


if __name__=='__main__':unittest.main()
