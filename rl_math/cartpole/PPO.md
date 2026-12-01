# PPO-Clip: first understand the surrogate

PPO keeps the collecting policy fixed as a reference while updating a new policy.
For a selected action, `r = exp(new_logp - old_logp)` is the new/old probability
ratio. With a fixed advantage A, maximize

`min(r*A, clip(r, 1-epsilon, 1+epsilon)*A)`.

For positive A, increases beyond `r=1+epsilon` give no further benefit to this
term. For negative A, decreases beyond `r=1-epsilon` give no further benefit.
The opposite directions still have a gradient: moving a good action's probability
down or a bad action's probability up remains penalized. The actual policy ratio
can leave the interval; this is not a hard constraint on probabilities or KL.

`algorithms.ppo.clipped_surrogate` returns per-transition maximization terms.
`ppo_clip_loss` negates their weighted mean for optimizer descent. Only the new
log-probabilities retain a graph; old log-probabilities, advantages and time
weights detach. At ratio1, the actor derivative agrees with a vanilla advantage
objective under matching weights, although the scalar loss values differ.

Hand example: epsilon.2, A=2 and ratios(.5,1,1.5) give terms(1,2,2.4).
For A=-2 they give(-1.6,-2,-3). This changes the actor objective, while GAE
changes the advantage estimate supplied to it; the two choices are independent.

Euclidean parameter distance does not directly measure changes in action
probabilities. Natural gradients use a local policy-space geometry; TRPO
approximately optimizes with an expected KL constraint. PPO-Clip is a simpler
first-order surrogate with no hard trust-region guarantee. This implementation
includes no natural-gradient or TRPO solver. See the [PPO paper](https://arxiv.org/abs/1707.06347)
and [Spinning Up derivation](https://spinningup.openai.com/en/latest/algorithms/ppo.html).

From this checkout's `rl_math`, use a new output directory:

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -p test_ppo_objective.py -v
uv run --locked python -m cartpole.ppo_figures --output-dir runs/ppo-surrogate
```

The selected two-panel figure is `figures/cartpole/ppo/surrogate.png`. It is
computed through the tested surrogate helper without training or sampling.
The complete notebook is assembled in the final stack layer for one final review.
