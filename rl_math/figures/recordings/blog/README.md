# Interactive learning curves for the post

`cartpole.html` and `lunar.html` are separate, self-contained publication figures.
Open either directly in a browser or embed it in the post. They need no server,
Python runtime, GPU, CDN, network request or adjacent asset files.

The default view is the multi-seed line chart. Hover/tap follows the nearest
actual evaluation checkpoint, marking every algorithm's point and showing its
mean and sample training-seed SD. Arrow keys also move between points. The
optional SD bands are descriptive, not confidence intervals. Curve means first
average the five evaluation returns within each training seed, then average
across training seeds. Every saved seed/evaluation is included.

The Episode time tab selects algorithm and one of four genuine checkpoints:

| Task | Checkpoints, in training interactions | Learning-curve study |
|---|---|---|
| CartPole-v1 | 0, 10,000, 20,000, 30,000 | Seven methods, three training seeds, five evaluations each |
| LunarLander-v3 | 0, 307,200, 716,800, 1,024,000 | Revised three-method study, five training seeds, five evaluations each |

These are four approximately evenly spaced saved stages, including endpoints;
no policies or trajectories are interpolated. The CartPole study includes PPO
and is distinct from the earlier six-method 100k/five-seed comparison. Lunar
uses the reviewed revised settings. Full per-method settings, architecture,
training conventions, selection, capture limits and source hashes are in each
figure's expandable setup panel. Equal interactions do not imply equal update
counts or an isolated algorithm comparison.

Each snapshot cycles the first two saved stochastic episodes from training
seed0, without choosing by score. Playback is 1x at20ms per transition and keeps
the actual final state. Every ending is held for1000ms before the next example.
Pause/restart/scrub controls allow longer inspection. Switching snapshots or
algorithms clears the old outcome and resets to the first example. Reduced-motion
preference starts playback paused; playback waits while the tab/view is hidden.

A green text banner identifies success, a red banner identifies failure, and
an amber banner identifies an incomplete/no-landing timeout. CartPole succeeds
only when it reaches the500-step cap without physical termination; a simultaneous
termination wins over the cap. Lunar uses the recorded outcome: a landing can
succeed before1000steps, while a crash/out-of-bounds/other termination or timeout
is not a successful landing. Physical landing includes off-pad rest and is
separate from a200-return threshold. No rule treats short duration alone as a
Lunar failure. Source failures remain included.

Drawing uses saved CartPole x/angle and Lunar body/leg poses, terrain and pad;
there is no new environment simulation or policy evaluation. CartPole drawing
coordinates are rounded to six decimals; full observations remain in the original
cache/canonical recordings. Legacy Lunar observation/raw-flag limitations remain
explicit in setup metadata. Camera coordinates and the original viewport stay
fixed. A lander above the viewport is labeled.

## Put the figures into the linked post

The post is `source/posts/rl-math.rst` on the blog's `post-rl-math` branch. Its
`source/conf.py` maps the `files` source directory to the public `files` path.
From the **blog checkout root**, copy the two HTML files into
`source/files/rl-math/`. `embed.rst` contains ready-to-paste raw-HTML iframe blocks
and direct-link fallbacks; paste them at the desired places in the post. No blog
configuration change or inline script in the post is needed.

From this experiment checkout's **rl_math** directory, set the blog checkout:

```bash
blog_checkout=/path/to/bjlkeng.github.io
mkdir -p "$blog_checkout/source/files/rl-math"
cp figures/recordings/blog/cartpole.html figures/recordings/blog/lunar.html "$blog_checkout/source/files/rl-math/"
```

After the usual blog build, the targets are `/files/rl-math/cartpole.html` and
`/files/rl-math/lunar.html`. The700px iframe accommodates either view on desktop
and mobile; expanded settings can scroll inside it. Each figure also works as a
standalone linked page. This change prepares the files/snippet; it does not
modify or deploy the blog repository.

## Rebuild and check

The generated publication files are intentionally versioned. Their source is
`recordings/blog.py` plus `recordings/blog.html`. Building reads saved metrics
and explorer traces only. The original study folders are required for a rebuild,
but not for viewing the HTML. From this worktree's **rl_math** directory, with
the preserved neighboring study worktrees:

```bash
uv sync --locked --extra lander
uv run --locked --extra lander python -m unittest discover -s tests -v
uv run --locked python -m recordings.blog --output runs/blog-new --cartpole-cache ../../rlmath-2gz.4-explorer/rl_math/runs/learning-explorer/trajectories.json --cartpole-runs ../../rlmath-2gz.4-explorer/rl_math/runs/learning-demo --lunar-cache ../../rlmath-tc6.7-revised/rl_math/runs/revised-explorer/trajectories.json --lunar-runs ../../rlmath-tc6.7-revised/rl_math/runs/revised-comparison
```

Use a new output directory each time. The command refuses overwrite and validates
both studies before writing output. Original runs, media, notebooks and services
are preserved. No experiment training is run.
