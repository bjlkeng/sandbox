import unittest
import torch
from algorithms.ppo import clipped_surrogate, ppo_clip_loss


class PPOObjectiveTests(unittest.TestCase):
    def test_hand_positive_negative_clipping_and_gradients(self):
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            ratios=torch.tensor([.5,1.,1.5,.5,1.,1.5],device=device,dtype=torch.float64)
            logp=(ratios*.5).log().requires_grad_()
            old=torch.full_like(logp,.5).log().requires_grad_()
            advantage=torch.tensor([2.,2.,2.,-2.,-2.,-2.],device=device,dtype=torch.float64,requires_grad=True)
            terms=clipped_surrogate(logp,old,advantage)
            torch.testing.assert_close(terms,ratios.new_tensor([1.,2.,2.4,-1.6,-2.,-3.]))
            gradient,old_gradient,adv_gradient=torch.autograd.grad(terms.sum(),(logp,old,advantage),allow_unused=True)
            torch.testing.assert_close(gradient,ratios.new_tensor([1.,2.,0.,0.,-2.,-3.]))
            self.assertIsNone(old_gradient);self.assertIsNone(adv_gradient)
    def test_ratio_one_agrees_with_vanilla_discounted_actor_gradient(self):
        theta=torch.nn.Parameter(torch.tensor([.2,-.3],dtype=torch.float64))
        advantage=torch.tensor([2.,-1.,3.],dtype=torch.float64)
        weights=torch.tensor([1.,.9,.81],dtype=torch.float64,requires_grad=True)
        logp=theta.log_softmax(0)[[0,1,0]]
        loss=ppo_clip_loss(logp,logp.detach().clone(),advantage,weights=weights)
        actual,weight_gradient=torch.autograd.grad(loss,(theta,weights),allow_unused=True)
        fresh=theta.log_softmax(0)[[0,1,0]]
        expected,=torch.autograd.grad(-(weights.detach()*advantage*fresh).mean(),theta)
        torch.testing.assert_close(actual,expected);self.assertIsNone(weight_gradient)
    def test_clipping_is_not_a_hard_ratio_bound(self):
        new=torch.tensor([.9,.1],dtype=torch.float64).log().requires_grad_()
        old=torch.tensor([.5,.5],dtype=torch.float64).log()
        terms=clipped_surrogate(new,old,torch.tensor([1.,-1.]))
        torch.testing.assert_close(terms,terms.new_tensor([1.2,-.8]))
        self.assertGreater((new-old).exp()[0].item(),1.2)
    def test_validation(self):
        x=torch.zeros(2)
        for epsilon in (0.,1.,float('nan')):
            with self.assertRaises(ValueError):clipped_surrogate(x,x,x,epsilon)
        for old,adv in (([0.],x),(x,[float('nan'),1.])):
            with self.assertRaises(ValueError):clipped_surrogate(x,old,adv)
        with self.assertRaises(ValueError):ppo_clip_loss(x,x,x,weights=[1.,-1.])
        with self.assertRaises(ValueError):clipped_surrogate(torch.full((2,),1000.),x,x)

if __name__=='__main__':unittest.main()
