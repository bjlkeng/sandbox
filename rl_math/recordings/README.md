# Reusable evaluation recordings

A `Recording` describes one saved policy snapshot and complete evaluation
episodes. Environment adapters own state dictionaries and drawing; the shared
code owns JSON validation, GIF timing and provenance. Export reads data only.
It does not import a trainer, run physics, or evaluate a policy.

Each episode saves T actions/rewards and T+1 states, including its actual final
state, reset seed, termination/truncation flags and ending event. State
dictionaries may also carry policy probabilities, values or recorded geometry.
`render_data` stores static per-episode drawing data such as terrain/vertices.
`overlays` carries snapshot-level summaries; the adapter defines their units.

Metadata names the environment/settings, algorithm/settings, training seed,
checkpoint and interaction count, evaluation settings, selection, versions and
physical timestep. A hand-chosen policy uses `snapshot_kind="frozen_policy"`
and no interaction count; it cannot masquerade as learned training history.
Checkpoint snapshots require their real seed, interaction count and reference.
Saved JSON is finite, canonical and versioned. Existing output files are rejected.

```python
from recordings import load_recording, export_gif

recording = load_recording("runs/captured.json")
# render(recording, episode_index, state_index, (width, height)) returns a PIL image.
export_gif(recording, render, "runs/new-episode.gif",
           episode=0, width=480, height=320, stride=4, speed=1, hold_ms=400)
```

The exporter includes step0 and the terminal/capped state even when the stride
does not divide the episode length. Each image lasts until the next selected
episode time, followed by an explicitly labeled final-state hold. GIF durations
are rounded to10ms; requests faster than that resolution fail. Stride controls
sampling, speed controls playback, and dimensions control output size.

The `.gif.json` sidecar records source/GIF SHA256, episode/seed/return/outcome,
selected steps, per-frame delays, actual encoded duration and dimensions.
Identical images may be coalesced by Pillow; both selected and encoded frame
counts are reported and total timing is checked. A palette sampled from all
frames includes colors that first appear late in playback. Regenerating with the
same record/renderer/options and software produces identical GIF/sidecar bytes.

From this checkout's `rl_math`:

```bash
uv sync --locked --extra lander
uv run --locked --extra lander python -m unittest discover -s tests -p 'test_recordings*.py' -v
```

## Physical-task adapters

`recordings.physical.from_explorer` imports an existing explorer trajectory
snapshot with its original run metadata. It checks selection indices, reset
seeds, checkpoint/stage, saved returns, lengths and Lunar outcomes. The shared
renderer draws recorded CartPole observations or Lunar body/leg poses; export
does not use Gymnasium, policy weights or new physics. GIF sidecars also retain
the snapshot's full settings/provenance metadata. The camera uses the original
physical viewport; geometry outside it is clipped, not relocated to fake a landing.

Legacy CartPole records omit individual rewards: the default +1-per-transition
rule is checked against the saved total. Legacy Lunar captures omit observation
vectors and retain cumulative rewards; their differences supply rewards and
missing observations stay `None`. Effective ending flags are derived from the
saved outcome with termination precedence; simultaneous raw flags were not
stored. These limitations are explicit in `capture_notes`, not reconstructed
from guessed dynamics. Geometry, original cumulative totals and outcomes remain.

For new capture, `capture_checkpoint(root, environment, method, training_seed,
stage, device=...)` loads a genuine saved snapshot and replays its original
stochastic evaluation. It retains actual observations/rewards/flags. Lunar
replays all original streams for identical GPU batch shapes; CartPole retains
the first two episodes of its sequential private stream. The extra evaluation
cost is recorded; no fitting or training occurs. The original device and exact
saved evaluation matches are required. Constructor randomness is restored, so
capture does not consume the caller's global Torch RNG.

## Gridworld and aggregate clocks

`recordings.gridworld.capture_gridworld` snapshots an existing fixed policy,
seeded episodes, exact values and all four action probabilities at a declared
remaining horizon. It performs no optimization. Callers may attach genuine
checkpoint metadata for a trained snapshot; hand-chosen fixtures have no
training-interaction count. Gridworld seconds per step are a display convention,
not a continuous physics clock. States include cell AND remaining time.

`render_episode` draws one actual path. `export_aggregate` animates prefixes of
evaluation episodes for a fixed policy, explicitly **not training progress**.
Visitation at remaining horizon h is divided by ALL episodes in the prefix;
episodes ending before h contribute zero mass and are counted separately.
This avoids inventing absorbing paths or silently renormalizing to survivors.
Values/arrows stay at the saved h, independent of each episode's current time.

`recordings.progress.export_progress` accepts algorithm groups of saved
checkpoint recordings. It requires exactly matched training interactions,
environment/settings, training/evaluation seeds, evaluation mode/cap and horizon.
Missing stages fail rather than being silently dropped or interpolated. Frozen
fixtures cannot be labeled as training history.

Physical-task overlays pool recorded decision states, excluding terminal states,
into fixed-bin occupancy distributions: angle/angular velocity for CartPole,
lander x/height for Lunar. Longer episodes contribute more states, as labeled.
Gridworld uses one fixed-horizon cell distribution divided by all episodes.
The common color scale/bins are fixed across algorithms and checkpoints. Return
dots are individual selected examples and bars are means; these small examples
are not the original full five-seed comparison or confidence intervals.

Both progress modes reuse the same GIF encoder, preserve their real stage/count
lists and source hashes in sidecars, and label presentation delay separately
from episode time and training wall time. The CLI and
worked notebook/gallery use these adapters. Existing experiment outputs remain preserved.

## Noninteractive commands

Separate capture/import from export. From `rl_math`, use a new output path on
every run. These examples run from the final delivery checkout without raw runs:

```bash
uv sync --locked --extra lander
recording_demo=$(mktemp -d)
uv run --locked python -m recordings episode figures/recordings/records/cartpole-full_return-30000.json --output "$recording_demo/cartpole.gif" --width 480 --height 320 --stride 4 --speed 1 --hold-ms 400
uv run --locked python -m recordings episode figures/recordings/records/lunarlander-ppo-1024000.json --output "$recording_demo/lunar.gif" --episode 0 --width 480 --height 320 --stride 4
uv run --locked python -m recordings aggregate figures/recordings/records/gridworld-safe_route.json --output "$recording_demo/gridworld.gif" --counts 1 4 16 64 --frame-ms 1000
```

Optional fixture capture evaluates a hand-chosen policy, with no optimization.
Both `uniform` and `safe_route` use the documented default Gridworld and seeds
0 through episodes−1. The CPU reference is available with `--device cpu`.

```bash
uv run --locked python -m recordings capture-gridworld --policy safe_route --episodes 64 --remaining 8 --device cuda --output "$recording_demo/captured-gridworld.json"
```

For retained physical explorer caches, supply their matching raw metrics root.
The following paths are examples: point them to the original saved study.
Imports verify saved seeds/stages/returns/lengths/outcomes and add source hashes.

```bash
uv run --locked python -m recordings import-explorer --environment CartPole-v1 --cache runs/learning-explorer/trajectories.json --run-root runs/learning-demo --method ppo --training-seed 0 --stage 30000 --output "$recording_demo/imported.json"
# Optional NEW evaluation replay, requiring original saved weights/device:
uv run --locked --extra lander python -m recordings capture-checkpoint --environment LunarLander-v3 --run-root runs/revised-comparison --method ppo --training-seed 0 --stage 1024000 --device cuda --output "$recording_demo/fresh-capture.json"
```

Progress takes JSON snapshots, grouped by their algorithm metadata. Every group
must contain exactly the same genuine interaction counts and evaluation setup.
This example uses all saved CartPole snapshots from the gallery builder:

```bash
uv run --locked python -m recordings progress runs/recordings-demo/records/cartpole-*.json --output "$recording_demo/progress.gif" --width 960 --height 720 --frame-ms 1000
```

Rebuild the complete 26-movie offline selectable gallery from retained caches
and matching raw metrics. The output directory must be new. This performs no
training or physical evaluation; it additionally evaluates two fixed Gridworld
fixtures on the declared device. The physical cache paths must already exist.

```bash
uv run --locked --extra lander python -m recordings.examples --output runs/recordings-demo --cartpole-cache runs/learning-explorer/trajectories.json --cartpole-runs runs/learning-demo --lunar-cache runs/revised-explorer/trajectories.json --lunar-runs runs/revised-comparison --device cuda
```

Open `runs/recordings-demo/gallery.html` directly in a browser. All media are
inlined; one GIF is active at a time, no server or internet required. Select
environment, clock, algorithm and initial/final snapshot; progress contains all
saved matched stages. The page displays complete per-method settings/selection.
The selected publication subset and final worked notebook are documented in
`figures/recordings/README.md`. Export sidecars record Python/Pillow/Matplotlib
versions in addition to the original environment versions. Reproducibility is
for the same renderer/options/software, not across rendering-library versions.


## Blog figures

`python -m recordings.blog` builds separate self-contained CartPole/Lunar pages
from the saved studies: full multi-seed learning curves with synchronized hover,
four genuine episode snapshots, explicit outcomes and a1000ms ending hold.
See `figures/recordings/blog/README.md` for exact build/test commands and the
copy-ready `embed.rst` matched to the post’s static-file mapping.
