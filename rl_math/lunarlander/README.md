# LunarLander: returns and physical outcomes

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
