import unittest
import torch
from algorithms.neural_actor_critic import actor_critic_losses

class NeuralActorCriticTests(unittest.TestCase):
    def test_hand_td_boundary_targets_original_time_and_detachment(self):
        for terminal,truncated,expected in ((False,False,6.),(False,True,6.),(True,False,2.)):
            actor=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64))
            value=torch.nn.Parameter(torch.tensor([4.],dtype=torch.float64))
            future=torch.tensor([8.],requires_grad=True,dtype=torch.float64)
            reward=torch.tensor([2.],requires_grad=True,dtype=torch.float64)
            logp=actor.log_softmax(0)[[1]]
            al,vl,adv,target=actor_critic_losses(logp,reward,value,future,[terminal],[truncated],[3],.5)
            self.assertEqual(target.item(),expected);self.assertFalse(target.requires_grad);self.assertFalse(adv.requires_grad)
            torch.testing.assert_close(al,-.5**3*(expected-4)*logp[0])
            self.assertEqual(vl.item(),(expected-4)**2)
            al.backward();self.assertIsNone(value.grad);self.assertIsNone(future.grad);self.assertIsNone(reward.grad)
            original=actor.grad.clone();vl.backward()
            torch.testing.assert_close(actor.grad,original)
            self.assertEqual(value.grad.item(),2*(4-expected))
    def test_n_step_endpoint_and_reset_safe_worked_targets(self):
        logp=torch.tensor([-.2,-.3,-.5],requires_grad=True,dtype=torch.float64)
        values=torch.tensor([4.,5.,6.],requires_grad=True,dtype=torch.float64)
        args=(logp,[1.,2.,100.],values,[5.,20.,8.],[False]*3,[False,True,False],[0,1,0],.5)
        old=actor_critic_losses(*args)
        one=actor_critic_losses(*args,n=1)
        for a,b in zip(old,one):torch.testing.assert_close(a,b,rtol=0,atol=0)
        _,_,adv,target=actor_critic_losses(*args,n=5,episode_count=2)
        torch.testing.assert_close(target,values.new_tensor([7.,12.,104.]))
        torch.testing.assert_close(adv,values.new_tensor([3.,7.,98.]))
        self.assertFalse(target.requires_grad);self.assertFalse(adv.requires_grad)
    def test_time_validation_and_episode_normalization(self):
        logp=torch.tensor([-.5,-.5],requires_grad=True);v=torch.zeros(2,requires_grad=True)
        args=(logp,[2.,4.],v,[0.,0.],[True,True],[False,False],[0,0],.5)
        a,_,_,_=actor_critic_losses(*args,episode_count=2)
        self.assertEqual(a.item(),1.5)
        with self.assertRaises(ValueError):actor_critic_losses(*args[:-2],[0.,.5],.5)

if __name__=='__main__':unittest.main()
