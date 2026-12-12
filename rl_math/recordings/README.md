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

The next layers add Gridworld aggregate overlays and the export CLI/final
worked examples. Existing experiment outputs remain preserved.
