"""One frozen-policy comparison; save raw batches and summarize without resampling.

From rl_math:
  python -m gridworld.gradient_probe run --output-dir runs/gradient-probe --device cuda
  python -m gridworld.gradient_probe summarize runs/gradient-probe/probe.json
"""

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from algorithms.actor_critic import one_step_td_gradient
from algorithms.advantages import gae_advantages, n_step_advantages
from algorithms.reinforce import full_return_gradient, reward_to_go_gradient
from common.gradient_metrics import summarize_gradients
from gridworld.baselines import MonteCarloBaseline, fit_monte_carlo_baseline
from gridworld.gradients import differentiate_policy
from gridworld.model import Action, Gridworld, State
from gridworld.policy import TabularSoftmaxPolicy
from gridworld.sampling import sample_episode
from gridworld.values import evaluate_policy


def collect_gradient_batches(
    world: Gridworld,
    policy: TabularSoftmaxPolicy,
    *,
    batch_seeds: Sequence[Sequence[int]],
    baseline: MonteCarloBaseline,
    gamma: float,
    reward_noise_std: float,
    imperfect_critic: Mapping[State, float | torch.Tensor] | None = None,
    gae_lambdas: Sequence[float] = (),
    n_steps: Sequence[int] = (),
) -> dict:
    """Compare Monte Carlo and optional TD estimators on paired independent batches.

    Each row is (1/N) sum_i gradient(episode_i). Distinct seeds across all
    batches provide independent sampler streams; the same episodes within a
    batch are reused across estimators to pair the comparison. Validate seed
    separation from the learned baseline before collecting any probes. Hold
    both the supplied policy and that separately fitted baseline fixed.

    Flatten all policy rows in insertion order, then NORTH/EAST/SOUTH/WEST;
    retain zero/unvisited rows. Save this basis, the exact gradient, every batch
    vector, settings, and timing. Computation stays on the policy device until
    detached batch means are copied to CPU for serialization/statistics.
    No policy updates, refits, or advantage normalization.

    Supplying imperfect_critic adds exact-critic TD, imperfect-critic TD, and
    the same imperfect table used only as a Monte Carlo baseline. Supply every
    nonterminal policy state, including remaining time. Copy/detach the table
    before sampling and force zero terminal bootstrap. The caller keeps it
    independent of probe actions/returns. Its origin need not be a learned fit;
    the short TD probe deliberately perturbs exact V to isolate critic error.
    Omit it to retain the original four-method Monte Carlo comparison.

    gae_lambdas and n_steps optionally add those advantages using exact V,
    the supplied learned baseline as a frozen critic, and imperfect_critic
    when present. Each uses whole complete episodes and outer gamma**t.
    Save method settings and copied critic tables; empty settings preserve the
    original comparison. Lambda 0 is TD; lambda 1 is the matching MC control.

    Learned-baseline results are conditional on this ONE fit. Its training
    seeds/counts are recorded separately; equal probe episode budgets do not
    imply equal total sampling costs. Caller supplies the matching world/policy
    used for fitting and must not relabel training episodes as probes.
    """
    batches = [list(seeds) for seeds in batch_seeds]
    if len(batches) < 2 or not batches[0] or any(len(b) != len(batches[0]) for b in batches):
        raise ValueError("supply at least two nonempty batches with equal episode counts")
    seeds = [seed for batch in batches for seed in batch]
    if (any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)
            or not set(seeds).isdisjoint(baseline.training_seeds)):
        raise ValueError("probe seeds must be distinct nonnegative integers, separate from training")
    if not 0 <= gamma <= 1 or gamma != baseline.gamma:
        raise ValueError("gamma must lie in [0, 1] and match the fitted baseline")
    if not np.isfinite(reward_noise_std) or reward_noise_std < 0:
        raise ValueError("reward_noise_std must be finite and nonnegative")

    lambdas = tuple(float(x) for x in gae_lambdas)
    steps = tuple(n_steps)
    if (any(not 0 <= x <= 1 for x in lambdas) or len(set(lambdas)) != len(lambdas)
            or any(type(n) is not int or n < 1 for n in steps) or len(set(steps)) != len(steps)):
        raise ValueError("supply distinct lambda values in [0,1] and distinct positive integer n_steps")

    states = tuple(policy.logits)
    parameters = tuple(policy.logits.values())
    device = parameters[0].device
    critic_values = None
    if imperfect_critic is not None:
        if any(s not in imperfect_critic for s in states):
            raise ValueError("imperfect_critic must cover every nonterminal policy state")
        critic_values = {s: torch.as_tensor(imperfect_critic[s], dtype=parameters[0].dtype,
                                          device=device).detach().clone() for s in states}
        if any(v.ndim != 0 or not torch.isfinite(v) for v in critic_values.values()):
            raise ValueError("imperfect_critic predictions must be finite scalars")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter()
    exact = differentiate_policy(world, policy, gamma)
    exact_values = {s: exact.values.v[s].detach() for s in states}
    estimates = {name: [] for name in ("full_return", "reward_to_go", "exact_v", "learned_mc")}
    if critic_values is not None:
        estimates.update({name: [] for name in ("imperfect_v", "td_exact", "td_imperfect")})
    tables, methods = {}, {}
    if lambdas or steps:
        tables = {"exact": exact_values,
                  "learned": {s: parameters[0].new_tensor(baseline(s)) for s in states}}
        if critic_values is not None:
            tables["imperfect"] = critic_values
        for critic in tables:
            for kind, settings in (("gae", lambdas), ("n_step", steps)):
                for setting in settings:
                    name = advantage_name(kind, critic, setting)
                    methods[name] = {"kind": kind, "critic": critic,
                                     "lambda" if kind == "gae" else "n": setting}
                    estimates[name] = []
    transitions = []
    for batch in batches:
        episode_gradients = {name: [] for name in estimates}
        transition_count = 0
        for seed in batch:
            episode = sample_episode(world, policy, seed=seed, reward_noise_std=reward_noise_std)
            transition_count += len(episode.steps)
            rewards = episode.rewards()
            for name in estimates:
                # Each estimator consumes its graph, so evaluate fresh log pi.
                logp = episode.log_probabilities(policy.log_probabilities)
                if name in methods:
                    spec = methods[name]
                    table = tables[spec["critic"]]
                    args = (rewards, torch.stack([table[x.state] for x in episode.steps]),
                            torch.stack([logp.new_zeros(()) if x.terminated else table[x.next_state]
                                         for x in episode.steps]),
                            [x.terminated for x in episode.steps], [False]*len(episode.steps), gamma)
                    advantage = (gae_advantages(*args, lambda_=spec["lambda"]) if spec["kind"] == "gae"
                                 else n_step_advantages(*args, n=spec["n"]))
                    times = logp.new_tensor([x.t for x in episode.steps])
                    surrogate = torch.dot(gamma**times * advantage, logp)
                    gradient = torch.autograd.grad(surrogate, parameters, materialize_grads=True)
                    gradient = tuple(g.detach() for g in gradient)
                elif name == "full_return":
                    gradient = full_return_gradient(logp, rewards, parameters, gamma)
                elif name in ("td_exact", "td_imperfect"):
                    table = exact_values if name == "td_exact" else critic_values
                    gradient = one_step_td_gradient(
                        logp, rewards, parameters, gamma,
                        values=torch.stack([table[step.state] for step in episode.steps]),
                        next_values=torch.stack([logp.new_zeros(()) if step.terminated else
                                                 table[step.next_state] for step in episode.steps]),
                        terminated=[step.terminated for step in episode.steps],
                    )
                else:
                    values = None
                    if name == "exact_v":
                        values = torch.stack([exact_values[step.state] for step in episode.steps])
                    elif name == "learned_mc":
                        values = baseline.for_episode(episode)
                    elif name == "imperfect_v":
                        values = torch.stack([critic_values[step.state] for step in episode.steps])
                    gradient = reward_to_go_gradient(logp, rewards, parameters, gamma, baselines=values)
                episode_gradients[name].append(torch.cat(gradient))
        for name in estimates:
            # Include every episode, even when it never visits a given logit row.
            estimates[name].append(torch.stack(episode_gradients[name]).mean(0).cpu().tolist())
        transitions.append(transition_count)

    result = {
        "schema_version": 1,
        "world": {"layout": list(world.layout), "horizon": world.horizon, "slip": world.slip,
                  "step_reward": world.step_reward, "goal_reward": world.goal_reward,
                  "hazard_penalty": world.hazard_penalty},
        "objective": {"name": "discounted start-state return", "gamma": gamma,
                      "exact_return": exact.values.start_return.item(),
                      "aggregation": "mean of whole episode gradient sums"},
        "policy": {
            "action_order": [action.name for action in Action],
            "gradient_order": "flatten rows in saved order, then action_order; include zero rows",
            "rows": [{"cell": list(s.cell), "remaining": s.remaining,
                      "logits": policy.logits[s].detach().cpu().tolist(),
                      "probabilities": policy.probabilities(s).detach().cpu().tolist()} for s in states],
        },
        "sampling": {"batch_count": len(batches), "episodes_per_batch": len(batches[0]),
                     "batch_seeds": batches, "reward_noise_std": reward_noise_std,
                     "transitions_per_batch": transitions, "paired_estimators": True},
        "baselines": {
            "full_return": {"method": "full_return_gradient", "baseline": None},
            "reward_to_go": {"method": "reward_to_go_gradient", "baseline": None},
            "exact_v": {"method": "reward_to_go_gradient", "baseline": "exact V at frozen policy",
                        "values": [exact_values[s].item() for s in states]},
            "learned_mc": {
                "method": "reward_to_go_gradient", "baseline": "frozen per-state mean of complete G_t",
                "values": [baseline(s) for s in states], "counts": [baseline.counts.get(s, 0) for s in states],
                "unseen_value": 0., "gamma": baseline.gamma,
                "training_seeds": list(baseline.training_seeds),
                "training_transitions": sum(baseline.counts.values()),
                "scope": "conditional on this single separately fitted table",
            },
        },
        "exact_gradient": torch.cat([exact.gradient[s] for s in states]).cpu().tolist(),
        "batch_estimates": estimates,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        "device": str(device), "dtype": str(parameters[0].dtype),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    if critic_values is not None:
        result["baselines"]["imperfect_v"] = {
            "method": "reward_to_go_gradient", "baseline": "same fixed table as td_imperfect",
            "values": [critic_values[s].item() for s in states],
        }
        result["critics"] = {
            name: {"method": "one_step_td_gradient", "critic": label,
                   "values": [table[s].item() for s in states],
                   "value_order": "policy.rows", "terminal_bootstrap": 0.,
                   "fixed_during_probe": True}
            for name, label, table in (("td_exact", "exact V at frozen policy", exact_values),
                                      ("td_imperfect", "caller-supplied imperfect table", critic_values))
        }
    if methods:
        result["advantage_methods"] = methods
        result["advantage_critics"] = {
            name: {"values": [table[s].item() for s in states], "value_order": "policy.rows",
                   "terminal_bootstrap": 0., "fixed_during_probe": True}
            for name, table in tables.items()}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result["runtime_seconds"] = {"measurement": perf_counter() - started}
    return result


def advantage_name(kind: str, critic: str, setting: float | int) -> str:
    """Stable JSON key shared by collector and reports."""
    return f"{kind}_{critic}_{setting:g}"


def run_short_probe(*, device: str = "cuda", include_td: bool = False) -> dict:
    """Fixed pilot: SHG, 32 batches x 8 probes, one separate 32-episode fit.

    Reuse the worked example's settings: horizon 2, no slip, gamma .5, sigma 2,
    pi=(.1,.2,.3,.4). Probes use seeds 0..255; training uses 1000..1031. Fit only
    once, with the same world, frozen policy, discount, and noise as the probes.
    The fit costs 64 additional transitions beyond the 512 shared probe steps.
    include_td also compares exact V with Vhat(H, remaining=1)=V(H,1)+4,
    exact everywhere else. This hand-set error needs no fitting data. Reuse
    that same table as a Monte Carlo baseline to isolate bootstrapping bias.
    """
    started = perf_counter()
    world = Gridworld(layout=("SHG",), horizon=2, slip=0.)
    policy = TabularSoftmaxPolicy({s: np.log([1., 2., 3., 4.]) for s in world.states()
                                  if not world.is_terminal(s)}, device=device)
    gamma, noise = .5, 2.
    fit_started = perf_counter()
    training = [sample_episode(world, policy, seed=s, reward_noise_std=noise) for s in range(1000, 1032)]
    baseline = fit_monte_carlo_baseline(training, gamma, device=device)
    fit_elapsed = perf_counter() - fit_started
    imperfect = None
    if include_td:
        with torch.no_grad():
            imperfect = {s: v.clone() for s, v in evaluate_policy(world, policy, gamma).v.items()}
            imperfect[State((0, 1), 1)] += 4.
    run = collect_gradient_batches(world, policy, batch_seeds=[list(range(i, i+8)) for i in range(0, 256, 8)],
                                   baseline=baseline, gamma=gamma, reward_noise_std=noise,
                                   imperfect_critic=imperfect)
    if include_td:
        run["critics"]["td_imperfect"].update(
            construction="exact V + 4 at H with one step remaining; exact elsewhere",
            training_transitions=0, scope="deliberate fixed error, not a fitted critic",
        )
    run["baselines"]["learned_mc"]["training_settings"] = "same world, policy, gamma, and noise as probes"
    run["runtime_seconds"].update(baseline_collection_and_fit=fit_elapsed,
                                  total_before_serialization=perf_counter() - started)
    return run


def summarize_probe(run: dict) -> dict:
    """Recompute all metrics from saved batch vectors and the saved exact reference."""
    return {name: summarize_gradients(estimates, run["exact_gradient"])
            for name, estimates in run["batch_estimates"].items()}


def save_probe(run: dict, output_dir: Path) -> None:
    """Save raw data and its reproducible summary to a new directory; never overwrite."""
    raw = json.dumps(run, indent=2, allow_nan=False) + "\n"
    summary = json.dumps(summarize_probe(run), indent=2, allow_nan=False) + "\n"
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "probe.json").write_text(raw)
    (output_dir / "summary.json").write_text(summary)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("run", help="collect the fixed short comparison")
    collect.add_argument("--output-dir", type=Path, required=True)
    collect.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    collect.add_argument("--td", action="store_true",
                         help="also compare exact/imperfect one-step TD and the same imperfect MC baseline")
    summarize = commands.add_parser("summarize", help="print summary JSON from raw data; no new episodes")
    summarize.add_argument("path", type=Path, help="saved probe.json")
    args = parser.parse_args(argv)
    if args.command == "summarize":
        print(json.dumps(summarize_probe(json.loads(args.path.read_text())), indent=2, allow_nan=False))
        return
    if args.output_dir.exists():
        parser.error("output directory already exists; choose a new path to preserve existing outputs")
    run = run_short_probe(device=args.device, include_td=args.td)
    save_probe(run, args.output_dir)
    print("estimator        squared bias   variance(B)       MSE   mean noise floor")
    for name, metrics in summarize_probe(run).items():
        print(f"{name:16s} {metrics['squared_empirical_bias']:12.6f} "
              f"{metrics['empirical_variance_trace']:13.6f} {metrics['mse']:9.6f} "
              f"{metrics['mean_noise_floor']:18.6f}")
    print(f"Saved probe.json and summary.json to {args.output_dir}")
    print(f"Device: {run['device']}; runtime (before serialization): "
          f"{run['runtime_seconds']['total_before_serialization']:.3f} s")


if __name__ == "__main__":
    main()
