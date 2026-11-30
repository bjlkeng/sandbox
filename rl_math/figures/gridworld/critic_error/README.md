# Critic error and GAE at a frozen policy

![Bias, variance, and MSE across lambda](metrics.png)

The columns compare **exact V**, **one separately learned MC table**, and
**exact V plus 4 at H with two steps remaining**. Blue curves are GAE at
lambda=(0, .5, .95, 1). Lambda=0 is one-step TD; lambda=1 is the matching
Monte Carlo baseline control for these complete episodes. Orange dashed
lines/bands show n=2; green dotted lines/bands show MC with the same critic
used only as a baseline. The three-step horizon makes n=2 an intermediate
return, rather than the full return used in the earlier two-step example.

The top row plots signed mean error for the declared **S/3 EAST** logit.
Hollow diamonds are its true conditional bias, computed from the known model.
Bars are approximate pointwise 95% paired whole-batch bootstrap intervals.
The bottom rows use **all 24 logit coordinates**, including unvisited rows:
sample covariance trace (B-1 denominator) and mean squared error of one
8-episode batch estimate. There is no division by parameter dimension. For the saved finite batches,
`MSE = squared_empirical_bias + (B-1)/B * sample_variance_trace`; the B-1
trace must be scaled to match the finite-sample decomposition.
Shaded horizontal bands are the same intervals for the n=2 and MC controls.
Vertical scales in the bottom rows are logarithmic.

## What this setting shows

Using a fixed state-only critic as a Monte Carlo baseline preserves the expected
gradient, even if its predictions are inaccurate. Bootstrapping instead inserts
next-state prediction errors into the target. Those errors depend on the sampled
action's outcome and can bias the gradient. Detaching targets removes unwanted
derivatives, but not statistical prediction error.

The controlled H/2 perturbation has a particularly readable answer. At S/3,
EAST leads to H/2 with probability .2, where the critic error is +4. Its
additional first residual is gamma*4=2. The next residual subtracts that same
error, so GAE's net extra signal is `2*(1-lambda)`. The expected S/3 gradient
bias is therefore `(1-lambda)*(-.04,.32,-.12,-.16)` in NORTH/EAST/SOUTH/WEST
order. The plotted EAST biases are **.32, .16, .016, 0**. n=2 bootstraps later
than H/2 and has no true bias from this selected error. This does not mean
n=2 removes arbitrary critic errors.

The learned table comes from 32 separate complete noisy episodes. It is fitted
without exact V, then frozen. For this one fit, the true S/3 EAST biases at the
four lambdas are approximately **-.1516, -.0725, -.0070, 0**. n=2 has true bias
**+.0132** at this coordinate; the matching MC baseline remains unbiased.
An unseen state/time row uses the existing zero fallback. Saved values/counts
make that fitting error inspectable. These conclusions are conditional on this
one fitted table, not an average over independently trained critics.

Measured all-coordinate batch MSEs are:

| Critic | TD / lambda=0 | lambda=.5 | lambda=.95 | MC / lambda=1 | n=2 |
|---|---:|---:|---:|---:|---:|
| Exact | 1.080 | 1.119 | 1.414 | 1.467 | 1.346 |
| Learned MC table | 1.284 | 1.242 | 1.517 | 1.572 | 1.393 |
| Exact plus H/2 error | 1.114 | 1.123 | 1.452 | 1.512 | 1.391 |

Longer estimates remove the selected bootstrap bias as they reach completed
returns, but expose more future reward/action randomness here. These MSE
observations do not establish a universal variance ranking or an optimal lambda.
A biased estimator can still have lower MSE at this batch size. At larger batch
sizes, variance shrinks while fixed bootstrap bias remains; that scaling is a
mathematical consequence, not a second experiment run here.

## Uncertainty and exact expectations

The intervals use **2,000 paired percentile bootstrap resamples**, each resampling
whole batch vectors with all coordinates and methods together. They are
approximate, pointwise, and conditional on one frozen fit. They do not include
fitting uncertainty or simultaneous coverage across lambdas/coordinates.
A noisy sample mean can differ from the reference even when the true bias is
zero. Squared empirical bias includes noise in the grand mean; the summary
retains that descriptive quantity and its estimated noise contribution, without
a naive confidence interval on its squared norm.

`summary.json` contains every method's means, variances, MSE, signed-bias
intervals for every coordinate, paired MSE differences from learned MC,
conditional true-bias vectors, critic tables, fit counts/seeds, settings,
budgets, device/versions and runtimes. Exact expectations use model-based
backward target/residual expectations and forward visitation probabilities,
then the tabular action score. This oracle does not call the sampled GAE/n-step
helpers or actor autograd. Tests independently enumerate complete paths with
slip and early goal endings and compare every coordinate.

## Declared settings and reproduction

- World SHG, **horizon 3**, slip 0, gamma .5, reward-noise sigma 2, fixed action
  probabilities (.1,.2,.3,.4) at every nonterminal state/time row.
- **128 independent batches of 8 episodes**; probe seeds **200000..201023**.
  All 22 saved estimators reuse the same episodes within each batch. Gradients
  use outer gamma**t and average whole episode sums. No normalization or updates.
- One **32-episode** MC regression fit, training seeds **1000..1031**, same
  world/policy/gamma/noise. It adds **95 transitions** to the **3,028 shared
  probe transitions**, for **3,123 total transitions**. Exact values/model
  calculations and the hand-set error add no sampled-data cost.
- The separate pilot uses 8 batches of 4 episodes, seeds **300000..300031**;
  it is validation only, excluded from the selected results.
- The full CUDA command took **20.733 seconds**, including serialization,
  intervals and plotting; measurement was **18.598 seconds**, fitting/collection
  .034 seconds, exact expectations .003 seconds. These are observations,
  not hardware benchmarks. Python 3.11.15, NumPy 2.4.6, PyTorch 2.15.0+cu132 /
  CUDA 13.2, Matplotlib 3.11.2, NVIDIA GeForce RTX 3090.

From this checkout's `rl_math` directory, use new output directories:

```bash
uv sync --locked
uv run --locked python -m gridworld.critic_probe run --pilot --output-dir runs/critic-pilot-review --device cuda
uv run --locked python -m gridworld.critic_probe run --output-dir runs/critic-review --device cuda
uv run --locked python -m gridworld.critic_probe report runs/critic-review/probe.json --output-dir runs/critic-replay-review
cmp runs/critic-review/summary.json runs/critic-replay-review/summary.json
cmp runs/critic-review/metrics.png runs/critic-replay-review/metrics.png
```

`run` retains all raw batch vectors and exact expectations in `probe.json`.
`report` rebuilds summary and figure from that JSON without sampling, fitting,
model evaluation or GPU computation. Use `--device cpu` for reference collection.
Existing output directories are refused. The selected `summary.json` and PNG
are versioned here; raw results remain in the implementation worktree's ignored
`runs/critic-probe/`, alongside the pilot and replay. Preserve that directory
when cleaning up the worktree. The notebook reads the selected report/PNG and
does not recollect this experiment when run.
