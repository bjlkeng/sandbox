import unittest
import torch
from algorithms.neural_reinforce import reinforce_loss,step_loss
from algorithms.neural_value import value_loss

class NeuralBaselineTests(unittest.TestCase):
    def test_worked_losses_and_parameter_separation(self):
        actor=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64))
        critic=torch.nn.Parameter(torch.tensor([1.,2.],dtype=torch.float64))
        logp=actor.log_softmax(0)[[0,1]]
        loss=reinforce_loss([logp],[[2.,4.]],.5,mode='reward_to_go',baselines=[critic])
        torch.testing.assert_close(loss,-(3*logp[0]+logp[1]))
        step_loss(loss,(actor,),torch.optim.SGD([actor],lr=.1))
        torch.testing.assert_close(actor,actor.new_tensor([.1,-.1]))
        self.assertIsNone(critic.grad)
        frozen_actor=actor.detach().clone();actor_gradient=actor.grad.clone()
        target=torch.tensor([4.,4.],requires_grad=True,dtype=torch.float64)
        regression=value_loss(critic,target)
        self.assertEqual(regression.item(),6.5)
        step_loss(regression,(critic,),torch.optim.SGD([critic],lr=.1))
        torch.testing.assert_close(critic,critic.new_tensor([1.3,2.2]))
        self.assertIsNone(target.grad)
        torch.testing.assert_close(actor,frozen_actor);torch.testing.assert_close(actor.grad,actor_gradient)
    def test_detachment_alone_does_not_recompute_prefit_baseline(self):
        actor=torch.nn.Parameter(torch.zeros(2));critic=torch.nn.Parameter(torch.tensor([1.,2.]))
        before=critic.detach().clone()
        loss=reinforce_loss([actor.log_softmax(0)[[0,1]]],[[2.,4.]],.5,
                            mode='reward_to_go',baselines=[before])
        with torch.no_grad():critic.add_(100.)
        loss.backward()
        torch.testing.assert_close(actor.grad,actor.new_tensor([-1.,1.]))
        self.assertIsNone(critic.grad)
    def test_invalid_value_targets(self):
        for target in ([1.],[1.,float('nan')]):
            with self.assertRaises(ValueError):value_loss(torch.ones(2),target)

if __name__=='__main__':unittest.main()
