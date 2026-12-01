# CartPole results and final notebook

Open `notebooks/02_cartpole.ipynb` with Python 3 (ipykernel). It connects the
network and estimator examples to the saved six-method comparison, policy slices,
and fixed-selection recordings. Run All performs the small worked examples and
reads the saved figures; it does not launch training. The ignored local review
copy, `runs/final-review/02_cartpole.ipynb`, also embeds all eight GIFs so the final
output can be reviewed without intermediate notebook versions.

## Reproduce from the frozen protocol

From the final stack checkout's `rl_math` directory, use new output directories:

```bash
uv sync --locked
# Rebuild figures from existing raw metrics, without training or evaluation.
uv run --locked python -m cartpole.comparison report runs/comparison --output-dir runs/report-replay
# Load existing checkpoints and render the predetermined examples; no training.
uv run --locked python -m cartpole.visuals runs/comparison --output-dir runs/visuals-replay --device cuda
```

The original raw runs, configurations, logs, pending batches and checkpoints are
preserved in ignored `runs/comparison`. The review checkout can point that path
to the comparison layer's retained data. A fresh clone needs those artifacts or
an explicit rerun of the frozen jobs:

```bash
uv run --locked python -m cartpole.comparison run --protocol figures/cartpole/comparison/protocol.json --output-dir runs/comparison --workers 3
uv run --locked python -m cartpole.visuals runs/comparison --output-dir runs/visuals --device cuda
```

Do not run the fresh-clone commands over existing run directories. The comparison
contains 30 runs, each collecting 100,000 training interactions; evaluation is
additional. A saved-config rerun starts from its seed rather than resuming
optimizer or environment state. The checked-in protocol records the CPU pilots,
limited rate selection and CUDA choice before the final runs. Settings were not
retuned after seeing final outcomes. See [comparison](comparison/README.md) for
results and their limitations.

## Selection and interpretation

![Fixed-input policy slices](policy_slices.png)

`policy_slices.png` uses **seed 0 final checkpoints** for all six methods, at
100,000 training interactions. Cart position and velocity are fixed at zero;
the axes span pole angle ±.209 radians and angular velocity ±2 rad/s. Color is
p(action 1 = push right); a white p(right) = .5 contour appears when it crosses
the slice. The plot hides responses to nonzero cart position/velocity and may
include states rarely visited by a policy. It is a view of the learned function,
not a complete characterization of control quality. In these seed-0 slices,
positive angular velocity tends toward pushing right and negative angular
velocity toward pushing left. The full-return boundary is offset above zero;
the bootstrapped policies have more tilted boundaries. This describes the
selected functions, not a causal explanation or universal quality ranking.

![All eight recording endpoints](recording_endpoints.png)

The recording selection was declared while final jobs were running, before GAE
final outcomes: **full-return and GAE, seed 0, initial and final checkpoints, the
first two fixed evaluation seeds 2000000000 and 2000000001**. Action sampling is
stochastic, with private generator seed 900000000 shared sequentially across the
two episodes, exactly as in evaluation. Every selected clip remains, including
physical failures. Reaching the external 500-step evaluation cap is truncation;
it is not a physical terminal event or proof of indefinite balancing.

Rendering uses Gymnasium's classic-control extra (pygame-ce), with Pillow GIF
encoding. Frames are 480×320, sampled every four interactions plus the ending
frame, displayed at 80 ms/frame. A shorter final interval is shown at the same
80 ms; playback is illustrative rather than a timing measurement. The static
`recording_endpoints.png` retains the final frame of every clip.
`visual_selection.json` records checkpoints, fixed inputs, slice grid extents/dimensions,
clip returns/flags/seeds and software versions. Full slice arrays remain in ignored `runs/visuals/metadata.json`. Same-device recording returns
are checked against saved evaluation returns. CPU/CUDA action draws need not
agree when replaying a checkpoint on a different device.

Only selected PNGs and metadata are versioned. GIFs and checkpoints remain in
ignored `runs/`. The tracked notebook uses `/files/runs/visuals/...` references;
its static figures work without the recordings. The ignored final review copy
embeds the GIF outputs. On a fresh rerun, set `RLMATH_EMBED_RECORDINGS=1` only for
a local ignored notebook copy.

To rebuild that copy after regenerating `runs/visuals`, use a new output folder:

```bash
RLMATH_EMBED_RECORDINGS=1 uv run --locked jupyter nbconvert \
  --to notebook --execute notebooks/02_cartpole.ipynb \
  --output 02_cartpole.ipynb --output-dir runs/final-review-rebuilt \
  --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=120
```

This executes examples and reads artifacts; it does not retrain. The source
notebook remains unchanged. Keep the resulting recording-bearing copy ignored.

## Open the final output

Launch Jupyter yourself so the login token is visible in your terminal. From the
final stack checkout's `rl_math` directory, with the local review copy present (replace the example hostname for remote use):

```bash
uv sync --locked
uv run --locked jupyter lab runs/final-review/02_cartpole.ipynb --no-browser \
  --ServerApp.root_dir="$PWD" --ServerApp.ip=127.0.0.1 \
  --ServerApp.port=8889 --ServerApp.port_retries=0 \
  --ServerApp.local_hostnames='["localhost","your-machine.your-tailnet.ts.net"]'
```

Open `http://localhost:8889/lab/tree/runs/final-review/02_cartpole.ipynb` and use
the printed token. Select Python 3 (ipykernel). The saved outputs are ready to
review; restarting and Run All only recomputes examples/loads saved artifacts.
For remote review, optionally proxy this port on the separate Tailscale port:

```bash
tailscale serve --bg --https=8443 http://127.0.0.1:8889
# Stop only this notebook proxy afterward:
tailscale serve --https=8443 off
```

The remote notebook URL is
`https://your-machine.your-tailnet.ts.net:8443/lab/tree/runs/final-review/02_cartpole.ipynb`.
Use Jupyter's printed token. This leaves the default HTTPS Serve mapping alone.
Server/proxy startup is provided for manual review; no review server is started
by the implementation checks.
