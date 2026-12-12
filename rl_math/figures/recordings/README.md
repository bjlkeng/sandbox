# Saved-recording publication examples

For the post, use the [two interactive learning-curve figures](blog/README.md):
CartPole and Lunar each have checkpoint hover values, four-stage episode
playback, explicit endings and a one-second pause. `blog/embed.rst` provides
ready-to-paste iframe embeds.

`notebooks/04_recordings.ipynb` explains the shared recording schema, episode
boundaries, clocks, denominators and selected failures/successes. It runs using
only the selected files in this directory. No raw training folders, GPU, policy
weights or new physics are needed for replay. Use the locked environment and
Python 3 (ipykernel); CUDA remains available for optional capture.

The selection was declared before generation: training seed 0, saved evaluation
example 0, initial/final individual clips, every genuine matched checkpoint for
aggregate movies. The complete local gallery includes all seven CartPole and
three revised Lunar algorithms plus two Gridworld fixtures: 26 GIFs. The small
versioned subset includes five canonical recordings and seven GIFs. It contrasts
full-return/PPO CartPole and MC-baseline/PPO Lunar examples, retaining failures.
It does not select a best seed. Both first saved examples remain in each JSON.

`manifest.json` records selection, every source recording hash, all per-method
settings and per-checkpoint example returns/outcomes. Physical distributions use
two predetermined episodes per method/stage, not the original five-seed study or
confidence intervals. Longer episodes contribute more decision states. Gridworld
fixtures accumulate seeds 0–63 at remaining=8; early-ended episodes remain in the
denominator with zero mass. There is no Gridworld training history in these
fixtures. Settings and provenance are also retained in each GIF sidecar.

Three clocks are explicit: episode time, evaluation-episode accumulation under
one fixed policy, and real checkpoint training interactions. Episode GIFs use
stride 4 (Gridworld 1), 1× playback and a 400ms final-state hold. Aggregate GIFs
use one second per prefix/checkpoint. Fixed bins, occupancy color scales and
return axes make checkpoint stages comparable. These delays are presentation
choices, not training wall time. Work counts can differ at equal interactions.

Physical drawings read saved observations/geometry. Legacy Lunar records lack
observation vectors and raw simultaneous ending flags; cumulative reward
differences and outcome-derived effective flags are explicitly identified.
Original terrain/pose coordinates and viewport are preserved. CartPole's legacy
+1 reward reconstruction is checked against the total. Fresh optional capture
saves actual observations/rewards/flags and verifies original evaluation streams.

From a checkout of the final delivery branch, with `rl_math` as working directory:

```bash
uv sync --locked --extra lander
uv run --locked --extra lander python -m unittest discover -s tests -v
uv run --locked jupyter lab notebooks/04_recordings.ipynb --no-browser --port=8893 --ServerApp.port_retries=0
```

Open the printed token URL on localhost:8893 and use Python 3 (ipykernel), then
Run All Cells. Choose an unused port if 8893 is occupied. For the established
Tailscale setup, replace the hostname below with your MagicDNS name and start
Jupyter yourself so the token remains in your terminal:

```bash
uv run --locked jupyter lab notebooks/04_recordings.ipynb --no-browser --ip=127.0.0.1 --port=8893 --ServerApp.port_retries=0 --ServerApp.local_hostnames=localhost,ubuntu-desktop.taila88fc6.ts.net
# In another terminal, after Jupyter starts:
tailscale serve --bg --https=8447 http://127.0.0.1:8893
```

Review URL: `https://ubuntu-desktop.taila88fc6.ts.net:8447/lab/tree/04_recordings.ipynb`.
Use the token from your own Jupyter terminal. Existing servers/proxies need no
changes. Stop this optional route with `tailscale serve --https=8447 off`.
Actual Tailscale/Jupyter services are not started by the implementation.

A new export from the selected JSON, with no CUDA/physics/model work:

```bash
recording_review=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' uv run --locked python -m recordings episode figures/recordings/records/cartpole-full_return-30000.json --output "$recording_review/cartpole.gif" --width 480 --height 320 --stride 4 --speed 1 --hold-ms 400
CUDA_VISIBLE_DEVICES='' uv run --locked python -m recordings aggregate figures/recordings/records/gridworld-safe_route.json --output "$recording_review/gridworld.gif" --counts 1 4 16 64 --width 760 --height 440 --frame-ms 1000
```

The output paths must be new. Sidecars carry renderer-software versions as well
as source-environment versions; identical software/options yield identical bytes.
See `recordings/README.md` for optional capture, import, progress and full-gallery
reproduction commands. The complete gallery/raw snapshots stay under ignored
`runs/`; their 84-snapshot summary and deliberately selected publication files
are retained here. Every existing experiment output remains preserved.
