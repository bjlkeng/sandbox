# LunarLander: returns and physical outcomes

The revised follow-up requested longer planning, lower/decaying PPO actor rates
and smaller complete MC batches. It uses `figures/lunarlander/revised-protocol.json`:
gamma=.999 for all, lambda=.98 for GAE/PPO, four complete episodes per MC packet,
and PPO 16×1024 packets, minibatch 64, entropy .01 and actor .0003 linearly to 0. The rate is
set at each packet's start, fixed through its minibatches. GAE keeps its original
16×128 packet, actor .001 and entropy 0 because its update-frequency change was not
requested. Critic rates/fitting rules, network, clipping, rewards, budgets and
evaluation settings are unchanged. PPO's total actor/critic update counts
change with its minibatch size. These are bundled changes, not an isolated ablation.

Original protocols/default Config records and figures remain available. The
schedule is opt-in through ScheduledConfig, so old config JSON still round-trips
without acquiring new fields. Actual optimizer rates and packet starts are logged.
All three 65,536-step seed 91 smoke runs completed before the revised 15-run protocol
was frozen. They check numerical behavior/runtime, not score-based selection;
their shorter run budgets produce faster decay than final runs.

From this checkout's `rl_math`, using new directories:

```bash
uv sync --locked --extra lander
uv run --locked --extra lander python -m lunarlander.revised pilot --output-dir runs/new-revised-pilot
uv run --locked --extra lander python -m lunarlander.revised freeze runs/new-revised-pilot --output runs/new-revised-protocol.json
uv run --locked --extra lander python -m lunarlander.comparison run figures/lunarlander/revised-protocol.json --output-dir runs/new-revised-comparison
uv run --locked --extra lander python -m lunarlander.revised_report runs/new-revised-comparison --output-dir runs/new-revised-report
uv run --locked --extra lander python -m lunarlander.explorer runs/new-revised-comparison --figure-dir runs/new-revised-report --output-dir runs/new-revised-explorer --device cuda
```

The full follow-up setup and reproduction notes are in
[REVISED.md](../figures/lunarlander/REVISED.md).
Every revised figure includes setup settings; `settings.png`, setup-comparison
JSON and the report expose all algorithm-specific values. The before/after
figure uses identical seed labels and evaluation stages. The animation page has
an expandable settings table. Raw runs and checkpoints remain ignored/preserved.

The sections below describe the original study and shared conventions.

Use discrete `LunarLander-v3` with its default physics and reward function:
eight state-vector coordinates (position, velocity, angle, angular velocity,
two leg contacts), four actions (off, left engine, main engine, right engine).
The optional dependency stays in this experiment's `lander` extra.

`environment.make_env` adds ending-event metadata without changing observations,
rewards or physics. `landed` means the Box2D body came to rest without body
collision or leaving the viewport. This includes off-pad landings. `crash`
means body collision; `out_of_bounds` is a separate failure. `timeout` means
the external evaluation cap of 1,000 transitions was reached without a task
termination. True termination takes precedence if both flags are set.

These metrics inspect `game_over`, normalized horizontal position and
`lander.awake`. They are tied to Gymnasium 1.4.0's inspected
[source](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/box2d/lunar_lander.py).
The final reward assignment can even overwrite a collision penalty with a
sleep bonus. Neither a final +100 nor a total return above 200 defines our
physical landing event. Return also contains shaping and engine costs; see
the [environment documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/).
Check these events when upgrading Gymnasium.

Training has no external TimeLimit, preserving complete terminal Monte Carlo
returns. Evaluation is separate and capped; a training rollout cutoff retains
its pre-reset successor's bootstrap and original episode time. Seeds and action
RNGs are separate from training. Evaluation batches policy inference on the
selected device and gives each episode a private NumPy action stream, permitting
independent replay. Greedy evaluation is an explicit alternative, not the default.

From this checkout's `rl_math`:

```bash
uv sync --locked --extra lander
uv run --locked --extra lander python -m unittest discover -s tests -p 'test_lunarlander*.py' -v
```

Tests exercise real seeded physics, a no-thrust body collision, a heuristic
settled landing, an external cap, RNG isolation and replay. They do not train.

## A separate neural benchmark convention

All three LunarLander methods use a **uniform mean over packet transitions**
for the actor. Targets still discount future rewards with gamma=.99. We omit
the outer gamma**episode_time from this neural benchmark, permitted by PLAN.md,
to avoid silently freezing late-episode behavior through vanishing time weights.
This is a declared change from the earlier CartPole study. These neural losses
are approximate training objectives, not exact gradients of the discounted
start-state return used by the frozen-policy gridworld probes. None of those
earlier helpers, experiments or results changes.

REINFORCE-with-baseline uses discounted returns from complete true-terminal
episodes, subtracts the pre-fit critic, takes one actor step, then fits the
critic. A packet contains one completed episode per environment. Streams that
finish wait for the others. A single long episode can delay the entire update;
at the interaction budget, all incomplete packet data is saved but never given
a fake terminal return. That lost update opportunity is part of the result.

GAE actor-critic and PPO collect the same number of transitions (16 environments
times 128 steps by default), use the same architecture/lambda and freeze the
same type of GAE advantage and A+V target. Each stream computes its recursion
separately. They can update within continuing physical episodes. Actor-critic
takes one full-packet actor step and four critic steps. PPO reshuffles the frozen
packet for up to four epochs of 256-transition minibatches; its existing KL guard
can stop actor and critic early. Equal interactions do not equal optimizer work.

Advantage standardization is enabled for all methods and changes the actor
signal only. Its same-packet statistics add another approximation, including
for Monte Carlo; the critic sees the original unnormalized targets. Entropy
regularization is zero. The two independent 64/64-tanh networks, critic rate,
gradient clipping and evaluation protocol are shared. Each model, target and
gradient resides on the selected device; CPU Box2D environments batch their
inference requests. Cached action rounds let evaluation pause mid-packet without
changing updates or the training action stream, checked numerically.

Run a small smoke into a new directory:

```bash
uv run --locked --extra lander python -m lunarlander.train --mode ppo --seed 91 --budget 2048 --eval-interval 2048 --eval-episodes 2 --device cuda --output-dir runs/lander-smoke
```

Bounded pilots are eight sequential 65,536-interaction jobs at seed 91:
all three methods on CPU/CUDA at actor rate .001, then GAE/PPO on CUDA at
.0003. Keep baseline at .001 and choose **one shared GAE/PPO rate** by the
average of their last two evaluation means across both algorithms, ties lower.
This small heuristic does not establish optimal hyperparameters. Pilot settings
and intended final seeds/budget are written before the jobs. CPU/CUDA differ in
initialization and sampling streams, so observed timing differences are not
isolated hardware speedups. Final runs use the requested RTX 3090.

```bash
uv run --locked --extra lander python -m lunarlander.pilots run --output-dir runs/lander-pilots
uv run --locked --extra lander python -m lunarlander.pilots freeze runs/lander-pilots --output runs/lander-protocol.json
```

`train --config saved/config.json --output-dir runs/new-name` starts the saved
seed/config from scratch. Existing directories are rejected. Run status,
failures and incomplete MC packets are retained. Checkpoints contain actor/critic
weights for evaluation; they do not contain the Box2D, optimizer and RNG state
required for exact training continuation. No exact mid-run resume is claimed.

## Frozen five-seed comparison

`figures/lunarlander/protocol.json` was committed before any final jobs. It
declares all settings, seeds 0–4, 1,024,000 training interactions per run and
11 real evaluation/checkpoint stages. Fifteen completed runs give 15,360,000
training interactions; pilots, interrupted attempts, evaluations and animation
replays are additional. The
driver runs three independent subprocesses on the GPU, retains logs and failed
directories, and audits budgets, configs, outcome counts and every checkpoint.

The original collection command was externally terminated with exit143 after
ten completed jobs. Three partial attempts are preserved in `runs/comparison`.
Their last saved checkpoints bound additional training work at 1,228,800–1,536,000
interactions; exact in-flight counters were lost. The unchanged remaining jobs
restart from seed in fresh `runs/comparison-recovery` directories, reusing the
ten completed jobs through local ignored symlinks. No partial attempt is chosen
for its score. The collection manifest and raw recovery summary disclose these
costs and separate completed-run timings from end-to-end elapsed time.

```bash
uv run --locked --extra lander python -m lunarlander.comparison run figures/lunarlander/protocol.json --output-dir runs/lander-comparison
uv run --locked --extra lander python -m lunarlander.comparison audit runs/lander-comparison
```

`run ... --resume` accepts the identical protocol and skips only fully audited
completed jobs. It never overwrites a running/failed directory or pretends to
resume its physics. Preserve failures and restart into a new output root if
necessary. The index exposes failure status instead of dropping those seeds.

## Selectable animations from real saved stages

The final offline page offers all three methods, five training seeds, eleven
checkpoint stages and two predetermined evaluation examples (330 trajectories).
It draws recorded Box2D body/leg poses and terrain, rather than simulating a
controller or inventing intermediate policies. Actions, cumulative rewards,
ending events, checkpoint paths and actual actor/critic/batch counts accompany
each trajectory. Algorithms share a playback clock and the chart selects stages.

Capture replays **all five** original evaluation streams, keeping GPU batch
shapes and action streams identical; only the first two predetermined episodes
are recorded for viewing. Every return, length and outcome is checked against
the original evaluations. Replay computation is additional to the training and
original evaluation counts. Both failures and landings remain selectable.

After rebuilding the report, use new output directories:

```bash
uv run --locked --extra lander python -m lunarlander.explorer runs/lander-comparison --figure-dir runs/new-report --output-dir runs/lander-explorer --device cuda
uv run --locked --extra lander python -m lunarlander.explorer runs/lander-explorer/trajectories.json --figure-dir runs/new-report --output-dir runs/lander-explorer-replay --replay
cmp runs/lander-explorer/lunarlander-explorer.html runs/lander-explorer-replay/lunarlander-explorer.html
```

The second command loads captured JSON only, with no training, model loading,
policy evaluation or GPU work. Open `lunarlander-explorer.html` directly in a
modern browser; it requires no server, CDN or network request. Select a method
for a larger view, then select a real checkpoint, seed and example. Seek, pause,
restart or change playback speed. Ended episodes retain their final frame.

The camera matches the environment viewport. An above-viewport indicator makes
upward flight visible without pretending it ended or landed. Stochastic episode
returns need not equal the learning curve's seed/evaluation average. Adjacent
MC stages may have identical weights while a complete-episode packet waits.
