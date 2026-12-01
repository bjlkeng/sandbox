# PPO: from a clipped objective to observed learning

The complete worked notebook is `notebooks/02b_ppo.ipynb` (Python 3 ipykernel).
Run All executes tiny synthetic examples and reads completed results; it does not
launch training jobs. The earlier `02_cartpole.ipynb` and its 100k/five-seed
experiment remain unchanged. The final local review copy is
`runs/final-review/02b_ppo.ipynb`; `runs/final-review/ppo-final.html` is an output-only
export. Its adjacent `cartpole-explorer.html` is a self-contained interactive page.

## What changed

The stack separates the pure clipped surrogate, frozen-batch optimizer, seeded
PPO runner/pilots, and this checkpointed demonstration/final notebook. The
surrogate changes the actor objective; GAE supplies an advantage estimate. Old
log-probabilities, advantages and value targets freeze across repeated epochs.
New packets come from fresh online collection. Clipping/optional KL stopping do
not guarantee monotonic actual improvement or enforce a hard trust region.

![Positive and negative advantages](surrogate.png)

The two seed-901 pilots used 10k interactions at actor rates .0003/.001. The declared
higher-final-pilot-mean rule chose .001 (ties lower), before demonstration jobs.
All settings, versions, actual update counts and timings are in `pilot_summary.json`.
The plots replay from retained raw metrics without training/evaluation/GPU work.

![Seeded PPO pilot diagnostics](pilot_diagnostics.png)

## A separate learning-stage demonstration

Seven methods × three training seeds × 30k training interactions, with five
stochastic evaluation episodes at 0,5000,...30000. This short demonstration is
for inspecting learning stages, not a new definitive benchmark. Baseline update
rules are preserved. The evaluation cadence changes from 10k to 5k, which also
splits actor-critic rollouts at different boundaries; these runs are not exact
prefixes of the previous 100k experiment.

![Seven-method learning curves](demo/learning.png)

Means and one sample SD span three training seeds, not confidence intervals.
The 500-step cap hides some differences; SD bands can extend outside the possible
return range. PPO retains the original discounted-start-state time weighting,
with N/E scaling for minibatch means. Long uncapped episodes can make weights
negligible or numerically zero. Stable capped curves alone do not establish
stable ongoing learning. MC unfinished episodes/incomplete batches stay unused
at the budget and are recorded. Packet sizes, rates, clipping and actual optimizer
work differ across procedures. The main controlled PPO optimizer comparison
remains in the later LunarLander epic; this epic includes no LunarLander work.

![Every demonstration seed](demo/seeds.png)

![PPO diagnostic trajectories](demo/ppo_training_diagnostics.png)

| Method | Final mean ± seed SD | Actor optimizer steps by seed |
|---|---:|---|
| full_return | 55.7 ± 28.5 | [72, 76, 55] |
| reward_to_go | 241.8 ± 94.5 | [36, 36, 37] |
| baseline | 256.7 ± 37.9 | [32, 37, 30] |
| td | 489.8 ± 17.1 | [1020, 1063, 1051] |
| n_step | 494.4 ± 9.7 | [984, 1009, 988] |
| gae | 500.0 ± 0.0 | [989, 985, 997] |
| ppo | 500.0 ± 0.0 | [1869, 1872, 1840] |

Original demonstration collection: 630000 training interactions and 182903 evaluation interactions.
Capturing the animations repeats another 73584 matched evaluation transitions;
rebuilding HTML from captured JSON needs no environment interactions.
Three concurrent CUDA jobs took7.9minutes on RTX 3090.
Timings are observations, not a hardware benchmark.

## Genuine checkpoints and selectable animations

`cartpole.learning_explorer` replays the first two evaluation episodes for every
method, seed and real saved stage:294 animations. Every return and length matches
the saved evaluation. Nothing is selected for a good score. All seven methods
play on a shared clock, or one can be enlarged. Choose a stage or click the chart;
the marker follows the selected checkpoint. Cards show real actor-step and
collection/update-batch counts. Short failures hold their ending frame. Adjacent
snapshots may have identical policies while a MC batch remains incomplete or
when actor updates vanish.

The cart/pole drawing interpolates real x/angle observations at 20 ms; it does not
simulate a different controller. Full states/actions remain in ignored JSON.
The HTML embeds gzip-compressed drawing coordinates and both charts, and works
without network requests/server in a browser supporting DecompressionStream.
The generated HTML, trajectories, logs and checkpoints stay ignored; only selected
figures/summary/protocol and static notebook outputs enter Git. Preserve those
ignored artifacts when cleaning merged worktrees.

## Reproduce without retraining

From the final stack checkout's `rl_math` directory, use new output directories:

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m cartpole.learning_demo report runs/learning-demo --output-dir runs/learning-report-review
uv run --locked python -m cartpole.learning_explorer runs/learning-demo --output-dir runs/learning-explorer-review --device cuda
# Rebuild HTML from captured trajectories; no policy evaluation or GPU work:
uv run --locked python -m cartpole.learning_explorer runs/learning-explorer/trajectories.json --replay --output-dir runs/learning-explorer-rebuilt
```

Reports and HTML were regenerated byte-for-byte. Full collection, only if desired
on a fresh copy without retained data (21 CUDA jobs; 630k training interactions,
evaluation additional):

```bash
uv run --locked python -m cartpole.learning_demo run figures/cartpole/ppo/demo/protocol.json --output-dir runs/learning-demo-new
```

Original/selected baseline and PPO configs are frozen in `demo/protocol.json`.
A config rerun restarts from its seed; it does not resume optimizer/env state.
The legacy runner's optional `--save-evaluation-checkpoints` was tested to leave
training/config/evaluation values unchanged. Only checkpoint recording is added;
no existing baseline algorithm or MSE coefficient is changed.

## Review the final notebook

Launch Jupyter yourself to see its token. From this checkout's `rl_math`, with
the prepared ignored review copy present:

```bash
uv sync --locked
uv run --locked jupyter lab runs/final-review/02b_ppo.ipynb --no-browser \
  --ServerApp.root_dir="$PWD" --ServerApp.ip=127.0.0.1 \
  --ServerApp.port=8890 --ServerApp.port_retries=0 \
  --ServerApp.local_hostnames='["localhost","your-machine.your-tailnet.ts.net"]'
```

Open `http://localhost:8890/lab/tree/runs/final-review/02b_ppo.ipynb`, use the printed
token and Python 3 (ipykernel). Replace the example hostname for remote use:

```bash
tailscale serve --bg --https=8444 http://127.0.0.1:8890
# Stop only the new notebook proxy afterward:
tailscale serve --https=8444 off
```

Remote URL:
`https://your-machine.your-tailnet.ts.net:8444/lab/tree/runs/final-review/02b_ppo.ipynb`.
The existing 8889 server/8443 proxy is preserved. Notebook execution is verified;
interactive server/proxy startup remains manual. Review code bottom-up in the
stack; no automatic merge/closure is performed.
