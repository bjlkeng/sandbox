"""Replay saved CartPole actors into a self-contained, selectable animation page."""
import argparse
import base64
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import platform

import gymnasium as gym
import numpy as np
import torch

from cartpole.comparison import METHODS
from cartpole.visuals import load_actor


@torch.no_grad()
def trace_actor(actor, seeds, *, action_seed, include_rewards=False):
    """Use exactly evaluation's private action stream; retain every observed state."""
    generator = torch.Generator(device=next(actor.parameters()).device).manual_seed(action_seed)
    traces = []
    with gym.make('CartPole-v1') as env:
        for seed in seeds:
            observation, _ = env.reset(seed=int(seed))
            states, actions, rewards, total = [observation.tolist()], [], [], 0.
            while True:
                action = int(torch.multinomial(actor.probabilities(observation), 1, generator=generator).item())
                observation, reward, terminated, truncated, _ = env.step(action)
                states.append(observation.tolist())
                actions.append(action)
                if include_rewards:
                    rewards.append(float(reward))
                total += float(reward)
                if terminated or truncated:
                    break
            traces.append(dict(environment_seed=int(seed), action_seed=action_seed,
                               states=states, actions=actions, length=len(actions),
                               return_=total, terminated=bool(terminated), truncated=bool(truncated)))
            if include_rewards:
                traces[-1]['rewards'] = rewards
    return traces


def collect(root, *, device='cuda'):
    """Fixed selection: every training seed, first two evaluation episodes, both checkpoints.

    No ranking, best-example selection, optimization, or new training is performed.
    Require the original device so every return/length can match saved evaluation.
    """
    root = Path(root)
    protocol = json.loads((root/'protocol.json').read_text())
    result = dict(schema_version=1, timestep_seconds=.02, cap=500,
                  selection='All training seeds; first two saved evaluation episodes; initial/final checkpoints.',
                  seeds=protocol['seeds'], methods={}, traces={},
                  versions=dict(python=platform.python_version(), torch=torch.__version__,
                                numpy=np.__version__, gymnasium=gym.__version__, matplotlib=version('matplotlib')))
    for mode in protocol['methods']:
        label, color = METHODS[mode]
        result['methods'][mode] = dict(label=label, color=color)
        result['traces'][mode] = {}
        for seed in protocol['seeds']:
            path = root/mode/f'seed{seed}'
            raw = json.loads((path/'metrics.json').read_text())
            if raw['config']['device'] != device or raw['config']['evaluation_greedy']:
                raise ValueError('Use the original device and saved stochastic evaluation configuration')
            stages = {}
            for stage, index in (('initial', 0), ('final', -1)):
                evaluation = raw['evaluations'][index]
                actor, checkpoint = load_actor(path/f'{stage}.pt', device)
                if checkpoint['train_interactions'] != evaluation['train_interactions']:
                    raise ValueError('checkpoint does not match its evaluation interaction count')
                traces = trace_actor(actor, evaluation['seeds'][:2], action_seed=900000000+seed)
                if ([t['return_'] for t in traces] != evaluation['returns'][:2] or
                        [t['length'] for t in traces] != evaluation['lengths'][:2]):
                    raise ValueError(f'replay differs from saved evaluation: {mode}, seed {seed}, {stage}')
                for example, trace in enumerate(traces):
                    trace.update(example=example, checkpoint=f'{mode}/seed{seed}/{stage}.pt',
                                 train_interactions=checkpoint['train_interactions'], saved_evaluation_matches=True)
                stages[stage] = traces
            result['traces'][mode][str(seed)] = stages
    return result


def page_data(raw):
    """Only x/theta are needed to draw; full-precision observations remain in raw JSON."""
    data = {k: v for k, v in raw.items() if k != 'traces'}
    data['traces'] = {}
    for mode, seeds in raw['traces'].items():
        data['traces'][mode] = {}
        for seed, stages in seeds.items():
            data['traces'][mode][seed] = {}
            for stage, examples in stages.items():
                data['traces'][mode][seed][stage] = [
                    {**trace, 'states': [[round(s[0], 6), round(s[2], 6)] for s in trace['states']]}
                    for trace in examples]
    return data


def write_page(raw, output_dir, figure_dir, *, template=None):
    """Inline data and plots: file:// works with no server, CDN, or network request."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output/'trajectories.json').write_text(json.dumps(raw, allow_nan=False, separators=(',', ':'))+'\n')
    html = (Path(template) if template is not None else Path(__file__).with_name('explorer.html')).read_text()
    payload = json.dumps(page_data(raw), allow_nan=False, separators=(',', ':')).encode()
    data = base64.b64encode(gzip.compress(payload, mtime=0)).decode('ascii')
    html = html.replace('__TRAJECTORIES__', data)
    for token, name in (('__LEARNING_IMAGE__', 'learning.png'), ('__SEED_IMAGE__', 'seeds.png')):
        encoded = base64.b64encode((Path(figure_dir)/name).read_bytes()).decode('ascii')
        html = html.replace(token, 'data:image/png;base64,'+encoded)
    (output/'cartpole-explorer.html').write_text(html)
    return output/'cartpole-explorer.html'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='retained comparison runs with initial/final checkpoints')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--figure-dir', type=Path, default=Path('figures/cartpole/comparison'))
    parser.add_argument('--replay', action='store_true', help='root is saved trajectories.json; rebuild HTML without policy evaluation')
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error('choose a new output directory')
    if args.replay:
        raw = json.loads(args.root.read_text())
    else:
        torch.set_num_threads(1)
        raw = collect(args.root, device=args.device)
    path = write_page(raw, args.output_dir, args.figure_dir)
    count = sum(len(examples) for seeds in raw['traces'].values() for stages in seeds.values() for examples in stages.values())
    print(f'Saved {count} matched-evaluation animations to {path}; no retraining.')


if __name__ == '__main__':
    main()
