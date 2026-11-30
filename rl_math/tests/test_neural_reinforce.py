import unittest
import torch
from algorithms.neural_reinforce import reinforce_loss,step_loss

class NeuralReinforceTests(unittest.TestCase):
    def test_hand_batch_full_return_gradient_and_update(self):
        theta=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64))
        logp=theta.log_softmax(0)
        loss=reinforce_loss([logp[[0]],logp[[1,0]]],[[2.],[-1.,4.]],.5)
        manual=-(2*logp[0]+1*(logp[1]+logp[0]))/2
        torch.testing.assert_close(loss,manual)
        result=step_loss(loss,(theta,),torch.optim.SGD([theta],lr=.1))
        torch.testing.assert_close(theta,theta.new_tensor([.05,-.05]))
        self.assertAlmostEqual(result['gradient_norm'],2**.5*.5)
    def test_reward_to_go_keeps_outer_discount_and_episode_average(self):
        theta=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64))
        logp=theta.log_softmax(0)
        loss=reinforce_loss([logp[[0]],logp[[1,0]]],[[2.],[-1.,4.]],.5,mode="reward_to_go")
        torch.testing.assert_close(loss,-(2*logp[0]+logp[1]+2*logp[0])/2)
        step_loss(loss,(theta,),torch.optim.SGD([theta],lr=.1))
        torch.testing.assert_close(theta,theta.new_tensor([.075,-.075]))
        with self.assertRaises(ValueError):reinforce_loss([theta[[0]]],[[1.]],mode="unknown")
    def test_rewards_detach_and_invalid_batches(self):
        p=torch.nn.Parameter(torch.zeros(2));r=torch.tensor([2.],requires_grad=True)
        loss=reinforce_loss([p.log_softmax(0)[[0]]],[r])
        loss.backward();self.assertIsNone(r.grad)
        for logps,rewards in (([],[]),([torch.zeros(1)],[]),([torch.zeros(1)],[[1.,2.]])):
            with self.assertRaises(ValueError):reinforce_loss(logps,rewards)
    def test_clipping_and_optimizer_ownership(self):
        p=torch.nn.Parameter(torch.zeros(1));q=torch.nn.Parameter(torch.zeros(1))
        with self.assertRaises(ValueError):step_loss(p.sum(),(p,),torch.optim.SGD([q],lr=.1))
        result=step_loss(100*p.sum(),(p,),torch.optim.SGD([p],lr=.1),max_grad_norm=1.)
        self.assertEqual(result['gradient_norm'],100.)
        self.assertAlmostEqual(p.item(),-.1,places=6)

if __name__=='__main__':unittest.main()
