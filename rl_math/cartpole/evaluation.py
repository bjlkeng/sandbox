"""Separate capped CartPole evaluation; never touches training RNG/environment."""
import gymnasium as gym
import torch

@torch.no_grad()
def evaluate(policy, seeds, *, action_seed=900000000, greedy=False):
    generator=torch.Generator(device=next(policy.parameters()).device).manual_seed(action_seed)
    returns,lengths=[],[]
    with gym.make('CartPole-v1') as env:
        for seed in seeds:
            obs,_=env.reset(seed=int(seed));total=0.;length=0
            while True:
                p=policy.probabilities(obs)
                action=int(p.argmax().item() if greedy else torch.multinomial(p,1,generator=generator).item())
                obs,reward,terminated,truncated,_=env.step(action)
                total+=float(reward);length+=1
                if terminated or truncated:break
            returns.append(total);lengths.append(length)
    return {'seeds':list(seeds),'returns':returns,'lengths':lengths,'interactions':sum(lengths),
            'mode':'greedy' if greedy else 'stochastic','cap':500}
