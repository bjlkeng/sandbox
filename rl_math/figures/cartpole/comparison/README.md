# Frozen CartPole comparison

This is one modest, predeclared six-method experiment, with five seeds per
method and 100,000 collected training interactions per run. The protocol froze
after the CPU validation/rate pilots and before final jobs. Raw metrics,
configurations, logs, pending batches and initial/final checkpoints remain in
ignored `runs/comparison`. The learner source matches GAE stack revision
`32b800c`; the comparison layer adds orchestration, reporting and selected figures.

![Learning curves](learning.png)

Each point is the mean of five separate stochastic evaluation episodes for
one training seed; curves average five training seeds. Ribbons are **one sample
SD across training seeds**, not confidence intervals. The fixed evaluation cap
is 500. Means ± SD may extend past the range of possible returns. Evaluation
resets/actions use separate recorded streams, shared across methods within a
matched training seed. No best-seed selection is used.

| Method | Final mean ± seed SD | Actor updates across seeds | Unupdated MC transitions | Updates clipped | Recorded norm zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| full_return | 90.2 ± 61.7 | 139–321 | 216–445 | 90.5–100.0% | 0.0–0.0% |
| reward_to_go | 360.8 ± 101.3 | 61–83 | 24–2858 | 96.9–100.0% | 0.0–0.0% |
| baseline | 309.0 ± 71.9 | 55–64 | 1248–3942 | 96.7–100.0% | 0.0–0.0% |
| td | 500.0 ± 0.0 | 3182–3231 | 0–0 | 3.8–9.6% | 64.2–85.2% |
| n_step | 500.0 ± 0.0 | 3167–3192 | 0–0 | 5.2–7.7% | 62.5–76.0% |
| gae | 500.0 ± 0.0 | 3170–3211 | 0–0 | 5.6–8.2% | 34.2–63.1% |

Ranges span the five runs. Final returns are capped evaluation scores, not the
discounted training objective. Exact collected training budget: 3,000,000;
additional evaluation interactions: 519,025. Three concurrent CUDA jobs
took 36.1 minutes of wall time. Per-run and evaluation timings remain
in `summary.json`; overlapping job times must not be added as wall time. These
are observations on an RTX 3090, not a CPU/GPU speed benchmark.

![Every seed trajectory](seeds.png)

## What the comparison can establish

In this frozen run family, all three bootstrapped variants reach the capped
final score for every seed. Their earlier trajectories sometimes regress.
Full-return remains lower, while reward-to-go and the MC baseline improve with
visible seed spread. Adding a critic does not guarantee a higher final score
than reward-to-go in this particular shared setting. This description is
conditional on the declared settings and capped metric; it is not a general
ranking or a significance claim.

The individual-seed panels expose variation and learning regressions hidden by
means. The 500-step cap hides differences among policies reaching that ceiling;
it does not establish equal uncapped performance or indefinite balancing. The
full-return, reward-to-go and baseline curves describe this shared configuration,
not a universal estimator ordering. A single CPU pilot seed and limited shared
rate selection do not establish each method's best settings. No final-result
retuning was performed, and solving CartPole was not a completion requirement.

Equal collected interactions do not mean equal optimizer work: MC averages eight
complete episode sums, while actor-critic updates bounded one-episode segments
and can change the policy within an episode. All use the same actor capacity,
but update counts/normalizations differ and critic methods fit five epochs per
actor step. MC leaves incomplete episodes and incomplete eight-episode batches
unused at the final budget; the table reports those tails. Clipping also affects
optimization, especially when raw gradients exceed 10. This is a comparison of
declared training procedures, not an isolated causal test of estimator variance.

![Gradient magnitude diagnostics](gradient_norms.png)

The gradient plot summarizes **raw pre-clipping actor L2 norms** over updates
and seeds in 10,000-interaction bins: line = median, band = interquartile range.
Policies and visited-state distributions change. This is magnitude variability,
not frozen-policy gradient-vector covariance or bias. Episode/segment sums and
update frequencies differ. Empty bins are gaps. Raw zeros and tiny positive norms are retained
in JSON; values below 1e-12 use that declared plotting floor.

Training disables the external time cap. The retained outer
`gamma**original_episode_time` decays within long surviving episodes, and
float32 weights or squared norms can underflow. A recorded norm of zero can
therefore coexist with small nonzero gradient coordinates: a CUDA check at
t = 8000 produced nonzero float32 coordinates while its float32 norm was zero
and its float64 norm was positive. Zero norms do not imply zero mathematical
gradient or zero statistical uncertainty. They are part of this implementation's
numerical behavior; no post-hoc algorithm change was made for the comparison.

## Frozen settings and replay

Training objective: gamma = .99 discounted return to **physical termination**,
without the external TimeLimit. Evaluation: undiscounted stochastic return,
standard cap 500, five fixed episodes at every 10,000 training interactions
plus initial/final. Actor and independent critic: two 64-unit tanh layers,
float32. Adam actor/critic rate .003, clip norm 10, one CPU thread; MC batch
eight complete episodes, critic five epochs, actor-critic rollout 32, n = 5,
lambda = .95. Advantage normalization and entropy bonus are disabled.

The nine retained pilots used seed 901 (excluded from final seeds 0–4): all six
methods on CPU at .003, baseline/GAE on CPU at .001, and a GAE CUDA timing/
functional check. The declared mean baseline/GAE pilot score selected the shared
.003 actor rate, with lower-rate tie breaking. CUDA follows the user's explicit
accelerator preference even though the tiny CPU pilot was faster. The full
pilot records/selection rule/common settings are in `protocol.json`.

From the final stack checkout's `rl_math` directory, use new output directories:

```bash
uv sync --locked
# Existing raw data: regenerate the summary and all three figures; no training.
uv run --locked python -m cartpole.comparison report runs/comparison --output-dir runs/report-replay
cmp figures/cartpole/comparison/summary.json runs/report-replay/summary.json
# Fresh collection only when explicitly desired (30 jobs; preserve existing data).
uv run --locked python -m cartpole.comparison run --protocol figures/cartpole/comparison/protocol.json --output-dir runs/comparison-fresh --workers 3
```

The report was independently rebuilt twice from the retained raw metrics;
summary JSON and all three PNGs matched byte for byte. Versions and individual
run diagnostics are saved in `summary.json`. Checkpoint slices/recordings and
exact final-notebook startup commands are in [the final review guide](../README.md).
