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

Hand example: epsilon .2, A=2 and ratios(.5,1,1.5) give terms(1,2,2.4).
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

## Freeze one rollout, then optimize it repeatedly

`freeze_rollout` snapshots detached copies of old selected-action log-probabilities,
all-action log-probabilities, rollout-time values, GAE advantages and A+V targets.
Call it immediately after collection, before changing either network. The
collecting policy/critic must stay unchanged during collection. Tensor contents
are treated as read-only throughout optimization. True termination zeros the
bootstrap; truncation/cutoffs retain their actual pre-reset next-state values.

For N transitions representing E episode segments, actor weights are
`(N/E) * gamma**original_episode_t`. A weighted mean therefore equals a discounted
sum divided by E; shuffled minibatches estimate that same full-packet objective.
Policy changes between packets can occur within an episode, so this remains an
approximate neural training procedure. Original times never reset at a cutoff.
As in the prior methods, long uncapped episodes can make these weights vanish.

`optimize_batch` shuffles the same fixed packet for explicit epochs/minibatches.
It recomputes only new-policy probabilities and current critic predictions.
The separate critic regresses to the fixed targets with ordinary MSE (no half).
Optional actor-advantage normalization never changes critic targets; normalization
and entropy bonuses default off. No optimizer or model parameters are shared.
After this optimization cycle, collect fresh data under the updated policy.

Before each minibatch, the full-packet sampled approximation to KL(old||new),
`mean(exp(new_logp-old_logp)-1-(new_logp-old_logp))`, is compared with `target_kl`.
If it exceeds the threshold, stop all further updates for this cycle. One step
can overshoot; stopping is a safeguard rather than a hard constraint. Passing
None disables it. Metrics also record the exact categorical KL over all actions,
ratio-outside-band fraction, entropy, actual actor/critic update counts and every
pre-clipping gradient norm. Ratio-outside-band fraction is not always the fraction
of terms whose gradient clipping removes: advantage sign matters.

```bash
uv run --locked python -m unittest discover -s tests -p test_ppo_batch.py -v
```

## Seeded PPO collect/optimize/evaluate cycle

`cartpole.ppo_train` uses the existing collector, independent actor/critic,
shared GAE and fixed-packet optimizer. Every cycle collects fresh transitions
under the updated actor, freezes old-policy data, then performs a bounded number
of shuffled epochs. Reusing only that recent on-policy packet is why PPO is
usually classified as on-policy. Online/offline describes where experience
comes from; it is a different distinction. This is online environment collection
with a temporary offline optimization phase, not historical off-policy replay.

Train to physical termination without an external time cap; evaluate separately
with cap500. Keep original episode-time discounts through rollouts. Exact
interaction budgets, actual optimizer counts, packet counts, shuffle seeds,
versions and runtime are recorded. Values/targets are fixed through each cycle.
Config reruns start from the saved seed; they do not resume optimizer/env state.
Every evaluation also saves a real checkpoint for the final animation timeline.

Two bounded CUDA pilots at seed 901 used 10,000 interactions each, actor rates
.0003/.001, critic rate .003, gamma .99, lambda .95, rollout 256, four epochs,
minibatch 64, epsilon .2, KL-stop .03, clip norm 10, no normalization or entropy bonus.
Five episodes are the runner default; these pilots used three at0/5000/10000.
The larger final pilot mean selects the rate for the later demonstration (ties
choose lower). This limited heuristic does not establish optimal settings.
Retained diagnostics include sampled/exact KL, outside-band fraction, entropy,
actual update counts and runtime. No requirement to solve/beat actor-critic.

From `rl_math`, choose new directories:

```bash
uv run --locked python -m cartpole.ppo_train run --seed 901 --budget 10000 --device cuda --actor-lr .001 --eval-interval 5000 --eval-episodes 3 --output-dir runs/ppo-smoke-review
uv run --locked python -m cartpole.ppo_train run --config runs/ppo-smoke-review/config.json --output-dir runs/ppo-smoke-replay
uv run --locked python -m cartpole.ppo_train show runs/ppo-smoke-review
uv run --locked python -m cartpole.ppo_diagnostics runs/ppo-smoke-review --output-dir runs/ppo-diagnostics-review
```

The selected `figures/cartpole/ppo/pilot_diagnostics.png` and pilot summary
rebuild byte-for-byte from raw metrics without training/evaluation/GPU work.
KL stopping is approximate; repeated use of a frozen packet and clipping do not
guarantee monotonic real returns. Stochastic evaluation and the cap also limit
what a short pilot can establish. Final notebook review remains in the last PR.

## Final learning-stage artifacts

The [final notebook/report guide](../figures/cartpole/ppo/README.md) connects the
surrogate, snapshots, optimizer checks and saved experiments. The user-requested
new short demonstration includes all seven methods and genuine checkpoints every
5,000 interactions. Its self-contained explorer supports stage/seed/example
selection, synchronized playback, actual optimizer counts and chart-linked stage
markers. It is separate from the earlier100k/five-seed experiment, with the
cadence/normalization/workload limitations stated explicitly.
