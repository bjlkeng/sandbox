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
