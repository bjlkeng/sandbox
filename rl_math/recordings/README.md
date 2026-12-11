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

The following stack layers add environment adapters, Gridworld aggregate
overlays, and the export CLI/final worked examples. No existing study is retrained.
