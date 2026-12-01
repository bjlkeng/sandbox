# CartPole experiments

`rollouts.py` retains observations, actions, rewards, final pre-reset observations,
termination/truncation flags and original episode times. A private action RNG
keeps training and evaluation draws separate. `smoke.py` exposes three short
REINFORCE examples. `train.py` saves one exact-budget run and can restart it from
its saved configuration (a rerun, not optimizer/RNG-state resumption).

The training objective is discounted return to **physical task termination**.
Training disables CartPole's external 500-step TimeLimit. Full-return uses G0
for every score; reward-to-go uses gamma**t*G_t; the baseline version uses
gamma**t*(G_t-Vhat). All average whole complete-episode sums. Baselines freeze
before the actor step; critic regression occurs afterward.

Evaluation is a separate undiscounted performance metric capped at500 steps,
using fixed evaluation seeds and private action draws. Evaluation interactions
are counted separately. The runner evaluates at exact interaction intervals and
the final budget. Unfinished episodes and completed-but-unupdated batches remain
in pending.json rather than becoming partial MC returns. Configuration, seed
lists, architecture, versions, raw update/evaluation metrics, runtime and initial/
final checkpoints remain in ignored runs.

From this checkout's rl_math directory, choose new output directories:

```bash
uv sync --locked
uv run --locked python -m cartpole.train run --mode baseline --budget 1000 --device cpu --eval-interval 500 --eval-episodes 2 --output-dir runs/train-review
uv run --locked python -m cartpole.train run --config runs/train-review/config.json --output-dir runs/train-replay
uv run --locked python -m cartpole.train show runs/train-review
```

`show` reads saved metrics without training. Timings can differ between reruns;
fixed-seed CPU update/evaluation values are tested for agreement. Defaults are
separate two64-unit tanh MLPs, float32, Adam, recorded gradient clipping (raw
pre-clip norms retained), one CPU thread, no advantage normalization/entropy bonus.

The `td` mode updates from bounded one-episode segments (at most32 steps), using
r+gamma*V(next) with zero bootstrap only at physical termination. A cutoff or
external truncation retains the final observation's value. Targets freeze before
both actor/critic steps; critic regression reuses those targets across its epochs.
Actor weights retain original episode times and SUM each segment (one episode
represented per update), rather than averaging transitions. Policies may change
between segments, so these training steps are not exact frozen full-episode
policy gradients. Raw update counts/segment times are recorded.

A2C commonly collects synchronously then updates from the resulting advantages.
A3C uses asynchronous workers updating shared parameters. These are collection/
update arrangements around actor-critic, not new advantage identities. This
implementation has one synchronous environment and no worker system.

The `n_step` mode reuses exactly the same update and rollout structure, selecting
`n_steps` rewards in the shared boundary-aware helper (default5). n=1 is identical
to TD on the same batch. A reset stops reward accumulation, while external
truncation and rollout cutoffs retain their own pre-reset final values. Original
times and update counts remain recorded. A worked reset-inside-batch test checks
targets(7,12,104) with n covering the available segments; it never includes the
reset episode's reward in an earlier target.

The `gae` mode selects the shared GAE helper (default lambda.95) with the same
frozen rollout-time predictions and Adam update. Its critic target is Ahat+Vhat,
formed BEFORE any optional actor-advantage normalization, and detached for every
critic epoch. Lambda0 matches TD; lambda1 matches the full bootstrapped rollout
return, with terminal/truncation/reset semantics inherited from the shared helper.
Configuration records lambda, rollout length, advantage_normalization(defaultfalse)
and entropy_coefficient(default0). Optional normalization changes only the actor
signal; an optional entropy bonus uses the same outer episode-time weights.
Both remain disabled in the declared comparison. Policy sampling provides
exploration; an entropy bonus can encourage less concentrated action probabilities.
GAE changes the estimator, while PPO would change the actor objective/optimizer
procedure; no PPO implementation is included in this epic.

## Frozen six-method comparison

`comparison pilot` runs CPU validation pilots at seed901, including a limited
baseline/GAE actor-rate check(.001,.003), and a CUDA timing/functional pilot.
The selected shared rate is.003; final jobs use CUDA as requested. Timing is
recorded, not presented as a hardware benchmark. The frozen protocol uses six
methods, seeds0..4,100000 training interactions each, five stochastic evaluation
episodes every10000 interactions plus initial/final, gamma.99, rollout32,n5,
lambda.95, two64-unit tanh MLPs, no normalization/entropy, and clip10.

```bash
uv run --locked python -m cartpole.comparison pilot --output-dir runs/pilots-review
uv run --locked python -m cartpole.comparison run --protocol figures/cartpole/comparison/protocol.json --output-dir runs/comparison-review --workers 3
uv run --locked python -m cartpole.comparison report runs/comparison-review --output-dir runs/comparison-report-review
```

Thirty raw runs/checkpoints remain ignored. Reports are regenerated from saved
metrics without training/evaluation/GPU computation. Learning ribbons are sample
SD across five seeds, not confidence intervals. Gradient norm median/IQR describes
changing-policy magnitude variability, not frozen-policy vector covariance/bias.
Actor update counts, clipping fractions and unused MC tails are retained so
differences in batching/optimization are visible. No universal ordering or solved-
task requirement is imposed, and no settings are retuned after final jobs start.

## Inspect saved policies

`visuals` loads existing checkpoints, plots fixed-input policy slices, and
records the predetermined before/after episodes without retraining:

```bash
uv run --locked python -m cartpole.visuals runs/comparison --output-dir runs/visuals --device cuda
```

Use a new directory. The final [notebook/report instructions](../figures/cartpole/README.md)
document selection, failures, output-only review, versions and all replay/startup
commands. Generated GIFs and checkpoints remain ignored.

## Selectable animation explorer

The explorer links the saved learning curves to synchronized cart/pole motion
for all six algorithms. Select a training seed (0–4), either of the first two
fixed evaluation episodes, and the initial or final checkpoint. Compare all six
at once or enlarge one algorithm; pause, scrub, restart or change playback speed.
Failed episodes hold their final frame while longer episodes continue.

From this checkout's `rl_math`, with the retained comparison data available:

```bash
uv sync --locked
uv run --locked python -m cartpole.explorer runs/comparison --output-dir runs/explorer --device cuda
# Open runs/explorer/cartpole-explorer.html directly in a browser; no server.
# Rebuild from saved trajectories without policy evaluation or CUDA work:
uv run --locked python -m cartpole.explorer runs/explorer/trajectories.json --replay --output-dir runs/explorer-replay
```

Choose new output directories. The generator loads the original-device saved
policies without training, reuses the saved stochastic evaluation seeds/action
streams, and requires all 120 replay returns and lengths to match the original
evaluations. It keeps full observations/actions in ignored `trajectories.json`;
the standalone HTML embeds gzip-compressed x/angle coordinates rounded to six decimals and both
selected PNG charts. It needs no network resources and works with `file://` in a current browser supporting `DecompressionStream`.
Raw trajectories and generated HTML stay ignored, like the existing recordings.

The drawing is a schematic replay of observed states, interpolated between 20 ms
observations. It does not run alternative physics in the browser. Only initial/
final checkpoints exist; intermediate learning-curve points have no recordings.
Examples are the first two evaluations for every training seed, without choosing
winners. Individual animation scores are not the chart's five-seed averages.
The page explains the 500-step ceiling and the meaning of the SD bands.
