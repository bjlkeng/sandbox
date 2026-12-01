from dataclasses import fields
import unittest
import torch
from algorithms.ppo_batch import freeze_rollout,optimize_batch,diagnostics
from cartpole.rollouts import Step
from common.networks import CategoricalMLPPolicy,ValueMLP


class PPOBatchTests(unittest.TestCase):
    def fixture(self,device='cpu'):
        torch.manual_seed(11)
        actor=CategoricalMLPPolicy(4,2,hidden_sizes=(),device=device,dtype=torch.float64)
        critic=ValueMLP(4,hidden_sizes=(),device=device,dtype=torch.float64)
        with torch.no_grad():
            for p in actor.parameters():p.zero_()
            for p in critic.parameters():p.zero_()
        steps=[Step((1.,0.,0.,0.),0,1.,(2.,0.,0.,0.),False,True,0,3,1),
               Step((0.,1.,0.,0.),1,2.,(0.,2.,0.,0.),True,False,1,0,2)]
        return actor,critic,steps
    def test_frozen_boundary_targets_and_original_time_weights(self):
        actor,critic,steps=self.fixture()
        with torch.no_grad():critic.network[0].weight[0,0]=2.
        batch=freeze_rollout(actor,critic,steps,gamma=.5,lambda_=.95)
        torch.testing.assert_close(batch.old_values,torch.tensor([2.,0.],dtype=torch.float64))
        torch.testing.assert_close(batch.targets,torch.tensor([3.,2.],dtype=torch.float64))
        torch.testing.assert_close(batch.advantages,torch.tensor([1.,2.],dtype=torch.float64))
        torch.testing.assert_close(batch.weights,torch.tensor([.125,1.],dtype=torch.float64))
        for field in fields(batch):
            x=getattr(batch,field.name)
            if isinstance(x,torch.Tensor):self.assertFalse(x.requires_grad)
    def test_repeated_epochs_do_not_change_frozen_data_and_separate_parameters(self):
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            actor,critic,steps=self.fixture(device)
            batch=freeze_rollout(actor,critic,steps,gamma=.9)
            before={f.name:getattr(batch,f.name).clone() for f in fields(batch) if isinstance(getattr(batch,f.name),torch.Tensor)}
            old_actor=[p.detach().clone() for p in actor.parameters()];old_critic=[p.detach().clone() for p in critic.parameters()]
            am=torch.optim.SGD(actor.parameters(),lr=.01);cm=torch.optim.SGD(critic.parameters(),lr=.01)
            metrics=optimize_batch(actor,critic,am,cm,batch,epochs=3,minibatch_size=1,target_kl=None,shuffle_seed=17)
            self.assertEqual(metrics['actor_updates'],6);self.assertEqual(metrics['critic_updates'],6)
            self.assertGreater(metrics['exact_kl'],0.)
            self.assertTrue(any(not torch.equal(p,b) for p,b in zip(actor.parameters(),old_actor)))
            self.assertTrue(any(not torch.equal(p,b) for p,b in zip(critic.parameters(),old_critic)))
            for name,x in before.items():torch.testing.assert_close(getattr(batch,name),x,rtol=0,atol=0)
            for p in actor.parameters():self.assertTrue(torch.isfinite(p.grad).all())
    def test_kl_early_stop_happens_before_next_optimizer_step(self):
        actor,critic,steps=self.fixture();batch=freeze_rollout(actor,critic,steps)
        with torch.no_grad():actor.network[0].bias.copy_(torch.tensor([3.,-3.]))
        before=[p.detach().clone() for p in actor.parameters()]
        result=optimize_batch(actor,critic,torch.optim.SGD(actor.parameters(),lr=.1),
            torch.optim.SGD(critic.parameters(),lr=.1),batch,target_kl=.001)
        self.assertTrue(result['early_stopped']);self.assertEqual(result['actor_updates'],0)
        self.assertGreater(result['approx_kl'],.001)
        for p,b in zip(actor.parameters(),before):torch.testing.assert_close(p,b)
    def test_normalization_changes_only_actor_signal_and_validation(self):
        actor,critic,steps=self.fixture();batch=freeze_rollout(actor,critic,steps)
        target=batch.targets.clone()
        result=optimize_batch(actor,critic,torch.optim.SGD(actor.parameters(),lr=.01),
            torch.optim.SGD(critic.parameters(),lr=.01),batch,epochs=1,normalize_advantages=True)
        torch.testing.assert_close(target,batch.targets)
        self.assertFalse(result['early_stopped'])
        for arguments in ({'epochs':0},{'minibatch_size':0},{'target_kl':0.}):
            with self.assertRaises(ValueError):optimize_batch(actor,critic,None,None,batch,**arguments)

if __name__=='__main__':unittest.main()
