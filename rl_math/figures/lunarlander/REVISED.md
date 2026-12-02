# Requested revised LunarLander setup

The follow-up applies recommendations 2, 3 and 4 as a joint configuration change.
The [frozen protocol](revised-protocol.json) was committed before final jobs;
the [short numerical/runtime smoke](revised-pilot/summary.json) did not select
settings by score. Original reports/raw runs/checkpoints remain preserved.

| Setting | Original | Revised |
|---|---|---|
| Gamma, all methods | .99 | .999 |
| GAE lambda, GAE/PPO | .95 | .98 |
| Complete MC episodes per packet | 16 | 4 |
| GAE packet | 16 × 128 transitions | 16 × 128, unchanged |
| PPO packet | 16 × 128 transitions | 16 × 1024 |
| PPO minibatch / epochs | 256 / up to 4 | 64 / up to 4 |
| PPO actor rate | .001 constant | .0003×(1−packet_start/budget) |
| PPO entropy coefficient | 0 | .01 |

GAE/MC actor rates remain .001. Critic rate .001, four full-packet MC/GAE critic
steps, PPO critic step per minibatch, norm limit .5, clip .2 / KL guard .03,
uniform transition actor means, advantage standardization, separate 64/64-tanh
networks, default physics/rewards, seeds 0–4, 1,024,000 training interactions/run
and five fixed stochastic evaluations per seed/stage (cap 1000) are preserved.
Training still has no external TimeLimit and incomplete MC packets are saved,
not fitted as terminal returns. Recommendation 1's more frequent GAE updates,
the SB3 baseline and the optional clipping ablation are outside this follow-up.

The retained critic fitting rule means four full-packet steps for MC/GAE and
one critic step per PPO minibatch. It does **not** mean an equal total number
of PPO critic steps: smaller minibatches change that workload, and the charts
report the actual counts. PPO and GAE also now have different rollout lengths.

The opt-in ScheduledConfig preserves original Config JSON. Actual optimizer rates
are logged once per packet; the first uses .0003 and the final partial packet
retains a small positive rate. The schedule reaches 0 at the budget, when no new
packet starts. Evaluation pauses do not advance or reset it. The short smoke
uses a shorter budget and therefore faster decay, not a prefix of the final job.

The reference PPO values for gamma/lambda/rollout/minibatch/entropy come from
[RL Zoo's LunarLander-v3 configuration](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml).
This is our educational trainer with the explicitly requested decay, not an SB3
implementation or a guarantee of convergence.

## Reading the updated figures

`revised/learning.png`, `seeds.png`, `outcomes.png`, `work.png` and
`ppo_diagnostics.png` identify their setup in the figure footer.
`settings.png` contains the complete per-method configuration table.
`before_after.png` overlays original/revised results at identical budgets and
evaluation stages, with both sets of settings. `learning_rate.png` checks the
actual recorded PPO optimizer rates against the declared schedule. JSON retains
all seed returns, rates, workload counts and exact setup differences.

Mean±one sample training-seed SD is descriptive, not a confidence interval.
Several knobs change together, and the methods have different update counts
and training distributions. The comparison cannot isolate an individual cause.
All poor outcomes remain. The notebook preserves the original study and adds a
clearly labeled revised section with setup tables and before/after results.

## Observed results

Mean ± sample training-seed SD; five fixed stochastic evaluations per seed.
Physical landings include off-pad rest. The 200-return reference is a separate
return threshold, not the landing definition or proof of reliable completion.

| Method | Original final return | Revised final return | Revised final landings |
|---|---:|---:|---:|
| REINFORCE + baseline | -22.5 ± 19.7 | -60.3 ± 89.0 | 0/25 |
| GAE actor-critic | -66.3 ± 22.0 | 161.8 ± 63.0 | 20/25 |
| PPO-Clip | 69.0 ± 141.9 | 234.9 ± 43.8 | 21/25 |

REINFORCE + baseline final seed means (seeds 0–4): 16.7, -32.1, -88.1, 3.8, -201.9. 0/5 seed means reached the 200-return reference.

GAE actor-critic final seed means (seeds 0–4): 79.8, 226.7, 111.1, 201.1, 190.2. 2/5 seed means reached the 200-return reference.

PPO-Clip final seed means (seeds 0–4): 276.4, 270.1, 166.6, 229.1, 232.3. 4/5 seed means reached the 200-return reference.

Smaller complete-episode MC packets still left **312,881 transitions**
unfitted across five runs (6.1% of collected MC training
data). The work plots and repeated checkpoint policies expose that waiting cost.
PPO used **317,664 actor steps**, versus 75,332 originally
(4.22×), with the same number of critic steps as actor steps.
Equal interactions therefore do not mean equal optimization work.

These are the observed results of the requested combined setup change. They
do not isolate gamma, lambda, entropy, rate decay, packet size or minibatch size.
All five seeds, failures and checkpoints are retained, with no post-result
retuning. The revised collection completed without interrupted attempts or
retries; original-study retry costs remain documented separately.

## Reproduce

From this branch checkout's `rl_math`, choose new output directories:

```bash
uv sync --locked --extra lander
uv run --locked --extra lander python -m unittest discover -s tests -v
uv run --locked --extra lander python -m lunarlander.comparison run figures/lunarlander/revised-protocol.json --output-dir runs/new-revised-comparison
uv run --locked --extra lander python -m lunarlander.comparison audit runs/new-revised-comparison
uv run --locked --extra lander python -m lunarlander.revised_report runs/new-revised-comparison --output-dir runs/new-revised-report
uv run --locked --extra lander python -m lunarlander.explorer runs/new-revised-comparison --figure-dir runs/new-revised-report --output-dir runs/new-revised-explorer --device cuda
uv run --locked --extra lander python -m lunarlander.explorer runs/new-revised-explorer/trajectories.json --figure-dir runs/new-revised-report --output-dir runs/new-revised-explorer-replay --replay
cmp runs/new-revised-explorer/lunarlander-explorer.html runs/new-revised-explorer-replay/lunarlander-explorer.html
```

Report and JSON-to-HTML replay use no training/model evaluation/GPU. Capture
replays all five original evaluation streams per checkpoint on the saved CUDA
device, verifies returns/lengths/outcomes, and records the first two examples.
These replay interactions are additional. The original study's interruptions
and retry costs stay documented in its separate completion manifest.

The user launches Jupyter to see its token, using Python 3 (ipykernel):

```bash
uv run --locked --extra lander jupyter lab notebooks/03_lunarlander.ipynb --no-browser \
  --ServerApp.root_dir="$PWD" --ServerApp.ip=127.0.0.1 \
  --ServerApp.port=8892 --ServerApp.port_retries=0 \
  --ServerApp.local_hostnames='["localhost","your-machine.your-tailnet.ts.net"]'
```

Use `http://127.0.0.1:8892/lab/tree/notebooks/03_lunarlander.ipynb` with the printed
token. For an optional separate proxy run
`tailscale serve --bg --https=8446 http://127.0.0.1:8892`, then use your MagicDNS
hostname on port 8446 with the same notebook path. Stop only that mapping with
`tailscale serve --https=8446 off`. These manual startup commands are not run by
the agent; existing notebook/proxy services remain untouched.
