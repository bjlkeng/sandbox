"""Bounded pilots and a protocol frozen before the final seed comparison."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from lunarlander.train import Config, train, write_json


def pilot_plan():
    base=Config(seed=91,budget=65536,eval_interval=32768,eval_episodes=5)
    jobs=[(f'{mode}-{device}-lr001',replace(base,mode=mode,device=device))
          for mode in ('baseline','gae','ppo') for device in ('cpu','cuda')]
    jobs += [(f'{mode}-cuda-lr0003',replace(base,mode=mode,actor_lr=.0003)) for mode in ('gae','ppo')]
    return dict(purpose='bounded single-seed pilots and sequential CPU/CUDA timing, not final data',
        jobs=[dict(name=n,config=asdict(c)) for n,c in jobs],concurrency=1,
        selection='Keep baseline actor.001. Select one shared GAE/PPO actor rate from .001/.0003 by average last-two-evaluation mean returns across both algorithms on CUDA; ties select lower. No tuning after final runs.',
        final_intent=dict(seeds=list(range(5)),budget=1024000,eval_interval=102400,eval_episodes=5))


def run(output_dir):
    root=Path(output_dir);root.mkdir(parents=True,exist_ok=False)
    plan=pilot_plan();write_json(root/'plan.json',plan)
    summary=[]
    for job in plan['jobs']:
        before=perf_counter()
        try:
            raw=train(Config(**job['config']),root/job['name'])
            summary.append(dict(name=job['name'],status=raw['status'],seconds=perf_counter()-before,
                train_interactions=raw['train_interactions'],evaluation_interactions=raw['evaluation_interactions'],
                evaluations=raw['evaluations'],actor_updates=raw['actor_updates'],critic_updates=raw['critic_updates'],
                runtime_seconds=raw['runtime_seconds']))
        except Exception as error:
            summary.append(dict(name=job['name'],status='failed',failure=repr(error),seconds=perf_counter()-before))
        write_json(root/'summary.json',summary)
    return summary


def freeze(root, output):
    root=Path(root)
    plan=json.loads((root/'plan.json').read_text())
    results=json.loads((root/'summary.json').read_text())
    configs={j['name']:j['config'] for j in plan['jobs']}
    if len(results)!=len(configs) or any(r['status']!='complete' for r in results):
        raise ValueError('retain failed/incomplete pilots and resolve before freezing')
    raw_runs={}
    for row in results:
        raw=json.loads((root/row['name']/'metrics.json').read_text())
        if raw['config']!=configs[row['name']] or raw['train_interactions']!=65536 or raw['status']!='complete':
            raise ValueError('pilot settings/budget mismatch')
        raw_runs[row['name']]=raw
    scores={}
    for suffix,rate in (('lr001',.001),('lr0003',.0003)):
        scores[rate]=float(np.mean([e['mean_return'] for mode in ('gae','ppo')
            for e in raw_runs[f'{mode}-cuda-{suffix}']['evaluations'][-2:]]))
    selected=max(scores,key=lambda rate:(scores[rate],-rate))
    cfgs={}
    for mode in ('baseline','gae','ppo'):
        cfg=Config(**configs[f'{mode}-cuda-lr001'])
        cfgs[mode]=asdict(replace(cfg,seed=0,budget=1024000,eval_interval=102400,
                               actor_lr=.001 if mode=='baseline' else selected))
    protocol=dict(schema_version=1,environment='LunarLander-v3',methods=list(cfgs),seeds=list(range(5)),
        configs=cfgs,stages=list(range(0,1024001,102400)),workers=3,
        pilot_plan=plan,pilot_results=results,shared_rate_scores={str(k):v for k,v in scores.items()},
        selected_shared_actor_lr=selected,
        objective='Uniform transition actor means for all methods; discounted MC/GAE targets gamma.99. Approximate neural benchmark, not the exact discounted-start-state gradient.',
        evaluation='Five separate fixed stochastic episodes per checkpoint, cap1000, private per-episode NumPy action RNG. All outcomes retained.',
        selection='First two evaluation episodes of every method, seed and stage for animations; no best-run selection.',
        limits='Five training seeds, five evaluation episodes per stage; mean±seed SD is not a confidence interval. Equal training interactions do not equal optimizer counts, training distributions, evaluation costs or wall time. CPU/CUDA pilot traces differ due to initialization/sampling devices; timings are observed workloads, not isolated hardware speedups.',
        restart='Completed jobs may be skipped after exact config/checkpoint validation. Failed jobs remain visible; weights alone cannot resume Box2D/optimizer/RNG state. Retry from seed into a new directory, never overwrite.')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as handle:
        json.dump(protocol,handle,indent=2,allow_nan=False);handle.write('\n')
    return protocol


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run');r.add_argument('--output-dir',type=Path,required=True)
    f=sub.add_parser('freeze');f.add_argument('root',type=Path);f.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='run':run(args.output_dir)
    else:
        p=freeze(args.root,args.output)
        print('Frozen shared GAE/PPO actor rate:',p['selected_shared_actor_lr'])


if __name__=='__main__':main()
