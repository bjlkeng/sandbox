"""A fixed critic-error experiment; replay raw gradient batches without sampling.

python -m gridworld.critic_probe run --pilot --output-dir runs/critic-pilot --device cuda
python -m gridworld.critic_probe run --output-dir runs/critic-probe --device cuda
python -m gridworld.critic_probe report runs/critic-probe/probe.json --output-dir runs/critic-replot
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from common.gradient_metrics import summarize_comparison
from gridworld.baselines import fit_monte_carlo_baseline
from gridworld.gradient_probe import advantage_name, collect_gradient_batches
from gridworld.model import Action, Gridworld, State
from gridworld.policy import TabularSoftmaxPolicy
from gridworld.sampling import sample_episode
from gridworld.values import evaluate_policy


CRITICS = {"exact": ("Exact V", "exact_v"), "learned": ("One learned MC fit", "learned_mc"),
           "imperfect": ("Exact V + 4 at H/2", "imperfect_v")}


def expected_gradients(world, policy, tables, *, gamma, lambdas, n_steps):
    """Exact population means from model expectations, independent of samples.

    Backward expectations of the residual recurrence and n-step targets give
    Q-like action signals. Forward visitation probabilities then weight the
    tabular score pi(a)*(signal(a)-mean_signal), with outer gamma**t. These
    are conditional on the supplied frozen critics. Independent zero-mean
    reward noise changes variance, not these means. No actor autograd or
    sampled-advantage helper is used in this oracle.
    """
    states = tuple(policy.logits)
    pi = {s: policy.probabilities(s).detach().cpu().numpy() for s in states}
    visit = dict.fromkeys(states, 0.)
    visit[world.start_state] = 1.
    for s in sorted(states, key=lambda s: -s.remaining):
        for a, pa in zip(Action, pi[s]):
            for o in world.transitions(s, a):
                if not world.is_terminal(o.next_state):
                    visit[o.next_state] += visit[s]*pa*o.probability

    expected = {}
    for critic, table in tables.items():
        def value(s):
            return 0. if world.is_terminal(s) else float(table[s])

        signals = {}
        for lambda_ in lambdas:
            mean_adv, q = {}, {}
            for s in sorted(states, key=lambda s: s.remaining):
                q[s] = np.array([sum(o.probability*(o.reward + gamma*value(o.next_state)
                                 + gamma*lambda_*mean_adv.get(o.next_state, 0.))
                                    for o in world.transitions(s, a)) for a in Action])
                mean_adv[s] = pi[s] @ q[s] - value(s)
            signals[advantage_name("gae", critic, lambda_)] = q
        previous = {s: value(s) for s in states}
        for n in range(1, max(n_steps, default=0)+1):
            q = {s: np.array([sum(o.probability*(o.reward + gamma*previous.get(o.next_state, 0.))
                                  for o in world.transitions(s, a)) for a in Action]) for s in states}
            previous = {s: pi[s] @ q[s] for s in states}
            if n in n_steps:
                signals[advantage_name("n_step", critic, n)] = q
        for name, q in signals.items():
            expected[name] = np.concatenate([
                gamma**(world.horizon-s.remaining)*visit[s]*pi[s]*(q[s] - pi[s] @ q[s])
                for s in states]).tolist()
    return expected


def run_experiment(*, device="cuda", pilot=False):
    """Declared once: SHG horizon3, sigma2, one fit, three critics, four lambdas.

    Full B128 x N8; pilot B8 x N4 uses a disjoint seed region. All methods
    share each episode; all batches have separate seeds, disjoint from the
    single 32-episode fit. The perturbed critic is exact except H/2 +=4.
    Its n=2 target no longer bootstraps from that particular erroneous row.
    No policies or critics are updated during probes.
    """
    import matplotlib

    started = perf_counter()
    settings = {"pilot": pilot, "batch_count": 8 if pilot else 128,
                "episodes_per_batch": 4 if pilot else 8,
                "lambdas": [0., .5, .95, 1.], "n_steps": [2],
                "probe_seed_start": 300000 if pilot else 200000,
                "training_seeds": list(range(1000, 1032)), "reward_noise_std": 2.,
                "bootstrap_resamples": 2000, "bootstrap_seed": 20261129,
                "perturbation": {"cell": [0, 1], "remaining": 2, "add": 4.}}
    world, gamma = Gridworld(layout=("SHG",), horizon=3, slip=0.), .5
    policy = TabularSoftmaxPolicy({s: np.log([1., 2., 3., 4.]) for s in world.states()
                                  if not world.is_terminal(s)}, device=device)
    fit_started = perf_counter()
    training = [sample_episode(world, policy, seed=s, reward_noise_std=2.)
                for s in settings["training_seeds"]]
    baseline = fit_monte_carlo_baseline(training, gamma, device=device)
    fit_seconds = perf_counter()-fit_started
    with torch.no_grad():
        exact = evaluate_policy(world, policy, gamma).v
        imperfect = {s: v.clone() for s, v in exact.items()}
        imperfect[State((0, 1), 2)] += 4.
    size, count, start = settings["episodes_per_batch"], settings["batch_count"], settings["probe_seed_start"]
    run = collect_gradient_batches(world, policy, batch_seeds=[list(range(start+b*size, start+(b+1)*size))
                                   for b in range(count)], baseline=baseline, gamma=gamma,
                                   reward_noise_std=2., imperfect_critic=imperfect,
                                   gae_lambdas=settings["lambdas"], n_steps=settings["n_steps"])
    tables = {c: dict(zip(policy.logits, record["values"])) for c, record in run["advantage_critics"].items()}
    oracle_started = perf_counter()
    expected = expected_gradients(world, policy, tables, gamma=gamma,
                                  lambdas=settings["lambdas"], n_steps=settings["n_steps"])
    oracle_seconds = perf_counter()-oracle_started
    # Complete-episode MC controls are unbiased conditional on any fixed table.
    for _, control in CRITICS.values():
        expected[control] = run["exact_gradient"]
    return {"schema_version": 1, "settings": settings, "run": run,
            "expected_gradients": expected, "report_versions": {"matplotlib": matplotlib.__version__, "cuda": torch.version.cuda},
            "budget": {"probe_episodes": count*size,
                       "probe_transitions": sum(run["sampling"]["transitions_per_batch"]),
                       "training_episodes": len(training), "training_transitions": sum(baseline.counts.values()),
                       "total_transitions": sum(run["sampling"]["transitions_per_batch"]) + sum(baseline.counts.values())},
            "runtime_seconds": {"collection_and_fit": fit_seconds, "measurement": run["runtime_seconds"]["measurement"],
                                "exact_expectations": oracle_seconds,
                                "total_before_serialization": perf_counter()-started}}


def summarize_experiment(raw):
    """Statistics, intervals and exact conditional biases from raw JSON alone."""
    run, settings = raw["run"], raw["settings"]
    comparison = summarize_comparison(run["batch_estimates"], run["exact_gradient"],
                                     comparison="learned_mc", bootstrap_seed=settings["bootstrap_seed"],
                                     resamples=settings["bootstrap_resamples"])
    row = next(i for i, s in enumerate(run["policy"]["rows"])
               if s["cell"] == [0, 0] and s["remaining"] == 3)
    coordinate = row*len(Action) + run["policy"]["action_order"].index("EAST")
    reference = np.asarray(run["exact_gradient"])
    true_bias = {name: (np.asarray(mean)-reference).tolist() for name, mean in raw["expected_gradients"].items()}
    return {"schema_version": 1, "settings": settings, "budget": raw["budget"],
            "runtime_seconds": raw["runtime_seconds"], "world": run["world"],
            "objective": run["objective"], "policy": run["policy"],
            "critics": run["advantage_critics"], "methods": run["advantage_methods"],
            "learned_fit": run["baselines"]["learned_mc"],
            "versions": run["versions"] | raw["report_versions"], "device": run["device"], "gpu": run["gpu"],
            "bias_coordinate": {"index": coordinate, "cell": [0, 0], "remaining": 3, "action": "EAST"},
            "true_bias": true_bias, "comparison": comparison,
            "interpretation": {
                "variance": "B-1 sample covariance trace across all 24 logit coordinates, not divided by dimension",
                "mse": "squared error of one N-episode batch gradient; squared empirical bias includes mean noise",
                "bias": "signed S/3 EAST mean error with exact conditional expectation from the known model",
                "intervals": "approximate pointwise 95% paired whole-batch percentile intervals; conditional on one frozen fit",
                "limitations": "no simultaneous coverage, no fitting uncertainty, no universal variance ranking",
                "endpoints": "lambda0=TD; lambda1=MC baseline for these complete episodes; n2 is intermediate",
                "budget": "all methods share probes; learning adds one separate 32-episode fit; exact model uses no sampled data"}}


def plot_experiment(summary):
    """One focused figure: lambda curves plus same-table MC and n=2 controls."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True, sharey="row")
    lambdas = summary["settings"]["lambdas"]
    index = summary["bias_coordinate"]["index"]
    methods = summary["comparison"]["estimators"]
    for column, (critic, (label, control)) in enumerate(CRITICS.items()):
        names = [advantage_name("gae", critic, x) for x in lambdas]
        n_name = advantage_name("n_step", critic, 2)
        for row, key in enumerate(("empirical_bias", "sample_variance_trace", "mse")):
            ax = axes[row, column]
            def point(name):
                m = methods[name]["metrics"][key]
                return m[index] if row == 0 else m
            def interval(name):
                ci = np.asarray(methods[name]["intervals"][key])
                return ci[:, index] if row == 0 else ci
            ax.plot(lambdas, [point(n) for n in names], "o-", color="#326d9c", label="GAE (0=TD, 1=MC)")
            ci = np.array([interval(n) for n in names])
            ax.vlines(lambdas, ci[:, 0], ci[:, 1], color="#326d9c")
            for name, color, style, legend in ((n_name, "#c47b20", "--", "n=2"),
                                                (control, "#278456", ":", "MC, same critic baseline")):
                ax.axhline(point(name), color=color, linestyle=style, label=legend)
                lo, hi = interval(name)
                ax.fill_between([0., 1.], lo, hi, color=color, alpha=.07)
            if row == 0:
                ax.axhline(0., color=".7", lw=1, zorder=0)
                ax.scatter(lambdas, [summary["true_bias"][n][index] for n in names],
                           marker="D", facecolors="none", edgecolors="black", s=25, zorder=4,
                           label="True GAE bias (model)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.15)
            ax.set_xticks(lambdas, ["0", ".5", ".95", "1"], rotation=90)
        axes[0, column].set_title(label)
        axes[2, column].set_xlabel("GAE lambda")
    axes[0, 0].set_ylabel("Signed bias: S/3 EAST gradient")
    axes[1, 0].set_ylabel("Sample variance trace (all 24 logits)")
    axes[2, 0].set_ylabel("MSE (all 24 logits)")
    for row, key in ((1, "sample_variance_trace"), (2, "mse")):
        if all(e["intervals"][key][0] > 0 for e in methods.values()):
            axes[row, 0].set_yscale("log")
    pilot = "PILOT / validation only: " if summary["settings"]["pilot"] else ""
    settings = summary["settings"]
    fig.suptitle(f"{pilot}Critic error and GAE at a frozen policy\n"
                 f"SHG, horizon 3, slip 0, gamma 0.5, sigma 2; B={settings['batch_count']}, "
                 f"N={settings['episodes_per_batch']}, pi=(.1,.2,.3,.4)", fontsize=12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .92), ncol=4, fontsize=9, frameon=False)
    fig.text(.5, .012, "Bars / bands: approximate pointwise 95% paired bootstrap intervals (2,000 resamples). "
             "Conditional on one separate 32-episode fit; no fitting uncertainty.", ha="center", fontsize=8)
    fig.subplots_adjust(left=.085, right=.98, bottom=.10, top=.85, wspace=.15, hspace=.18)
    return fig


def write_report(summary, output_dir):
    import matplotlib
    import matplotlib.pyplot as plt

    (output_dir/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    fig = plot_experiment(summary)
    try:
        fig.savefig(output_dir/"metrics.png", dpi=160, facecolor="white",
                    metadata={"Software": f"Matplotlib {matplotlib.__version__}"})
    finally:
        plt.close(fig)


def save_experiment(raw, output_dir):
    """Write raw vectors, exact expectations and report; refuse existing outputs."""
    encoded = json.dumps(raw, indent=2, allow_nan=False)+"\n"
    summary = summarize_experiment(raw)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir/"probe.json").write_text(encoded)
    write_report(summary, output_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--pilot", action="store_true")
    run.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run.add_argument("--output-dir", required=True, type=Path)
    report = commands.add_parser("report")
    report.add_argument("path", type=Path)
    report.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("choose a new output directory to preserve previous results")
    import matplotlib
    matplotlib.use("Agg")
    started = perf_counter()
    if args.command == "run":
        raw = run_experiment(device=args.device, pilot=args.pilot)
        save_experiment(raw, args.output_dir)
        print(f"Collected {raw['budget']['probe_episodes']} shared probe episodes; budget {raw['budget']}")
    else:
        summary = summarize_experiment(json.loads(args.path.read_text()))
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_report(summary, args.output_dir)
        print("Rebuilt from raw JSON without sampling, fitting, exact evaluation or GPU computation.")
    print(f"Saved report to {args.output_dir}; command elapsed {perf_counter()-started:.3f}s")


if __name__ == "__main__":
    main()
