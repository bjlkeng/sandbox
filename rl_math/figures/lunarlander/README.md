# LunarLander final comparison and review

The experiment compares baseline REINFORCE, GAE actor-critic and PPO-Clip, using
the [frozen protocol](protocol.json) committed before the final jobs. All five
seeds and unsuccessful behavior are retained. The selected `comparison/` files
are rebuilt from raw JSON; the notebook does not retrain the study.

## Read the figures

* `learning.png`: mean of five training-seed evaluation means ± one sample seed
  SD, not a confidence interval. Each seed uses five fixed stochastic evaluation
  episodes per stage. The 200-return line is a reference, not the physical landing
  definition or proof of reliable solution across seeds.
* `seeds.png`: every training-seed trajectory, with the mean in black. No best
  checkpoint or seed is selected for the main comparison.
* `outcomes.png`: settled non-crashing landings, body collisions, out-of-bounds,
  external timeouts, episode lengths and observed elapsed time. Landings include
  off-pad rest. Return includes shaping and engine costs and may disagree with
  physical success. Time includes evaluation and contention between concurrent
  runs; it is not an isolated speed benchmark.
* `work.png`: actual actor/critic optimizer counts and unfitted packet transitions
  at the budget. Complete-episode MC can wait indefinitely on one survivor while
  companion streams are idle. The pending packet is saved instead of assigned a
  fake terminal return. GAE/PPO can update within continuing physical episodes.
* `ppo_diagnostics.png`: all seeds' approximate KL, outside-band ratio fraction,
  entropy and updates per fresh packet, without smoothing. The KL threshold is
  checked before each minibatch and can be overshot by one step. Outside-band
  ratios do not imply every affected term has a clipped gradient.

All methods use 8-input/4-action, separate 64/64-tanh actor/critic networks,
uniform transition actor means, gamma=.99 targets, advantage standardization,
entropy coefficient0 and gradient norm limit.5. This is an approximate neural
benchmark convention, explicitly different from the earlier outer-discounted
CartPole objective. MC uses complete discounted returns and pre-fit values.
GAE/PPO match lambda=.95, 16×128-transition packets, actor.001 and critic.001.
GAE takes one full-packet actor and four critic steps; PPO can take32minibatch
steps (4epochs, size256) subject to clip.2 and approximate-KL limit.03. There
is no isolated clipping ablation or universal algorithm-ranking claim.

Eight bounded seed91 CPU/CUDA/rate pilots are retained in `pilots/`. The declared
last-two-evaluation score across GAE/PPO selected their shared rate before final
jobs. See [the implementation guide](../../lunarlander/README.md) for details.

## Reproduce and preserve outputs

From this branch checkout's `rl_math`, use new output directories:

```bash
uv sync --locked --extra lander
uv run --locked --extra lander python -m unittest discover -s tests -v
uv run --locked --extra lander python -m lunarlander.pilots run --output-dir runs/new-pilots
uv run --locked --extra lander python -m lunarlander.pilots freeze runs/new-pilots --output runs/new-protocol.json
uv run --locked --extra lander python -m lunarlander.comparison run figures/lunarlander/protocol.json --output-dir runs/new-comparison
uv run --locked --extra lander python -m lunarlander.comparison audit runs/new-comparison
uv run --locked --extra lander python -m lunarlander.report runs/new-comparison --output-dir runs/new-report
```

`report` reads raw metrics, index and protocol only, not models/checkpoints. It
needs no training, evaluation or GPU computation. Rerun it into another new
directory to reproduce the JSON and PNGs byte-for-byte. If using the retained
original runs, substitute that root for `runs/new-comparison`. Original runs
stay in the comparison worktree; copying source alone does not copy ignored data.

The notebook is `notebooks/03_lunarlander.ipynb`, Python 3 (ipykernel).
Run All reads the selected reports and executes small CUDA examples only. To
open it manually from `rl_math`:

```bash
uv run --locked --extra lander jupyter lab notebooks/03_lunarlander.ipynb --no-browser \
  --ServerApp.root_dir="$PWD" --ServerApp.ip=127.0.0.1 \
  --ServerApp.port=8891 --ServerApp.port_retries=0 \
  --ServerApp.local_hostnames='["localhost","your-machine.your-tailnet.ts.net"]'
```

Use the locally printed token at
`http://127.0.0.1:8891/lab/tree/notebooks/03_lunarlander.ipynb`.
Replace the hostname if using a Tailscale proxy. The user starts the review
server; the agent does not modify existing notebook/proxy services.

The final animation layer supplies `lunarlander-explorer.html`: all three methods,
five seeds, eleven genuine checkpoints and the first two evaluation episodes,
330 selectable trajectories. Capture replays all five evaluation streams to keep
original GPU batch shapes, validates returns/lengths/outcomes, then records only
the two declared examples. The offline page replays recorded body/leg geometry
and terrain with synchronized playback and chart-linked stage selection. It
does not simulate another policy, synthesize intermediate weights or pick wins.
