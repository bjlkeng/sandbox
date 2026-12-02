"""Execute and audit the frozen comparison; never retune or overwrite a run."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from lunarlander.train import write_json


def audit_run(root, config, stages):
    root=Path(root)
    raw=json.loads((root/'metrics.json').read_text())
    if raw['config']!=config or raw['status']!='complete' or raw['train_interactions']!=config['budget']:
        raise ValueError(f'incomplete or mismatched run: {root}')
    if [e['train_interactions'] for e in raw['evaluations']]!=stages:
        raise ValueError(f'evaluation stages mismatch: {root}')
    if [c['train_interactions'] for c in raw['checkpoints']]!=stages:
        raise ValueError(f'checkpoint stages mismatch: {root}')
    for checkpoint in raw['checkpoints']:
        if not (root/checkpoint['path']).is_file():
            raise ValueError(f'missing checkpoint: {root}')
    for e in raw['evaluations']:
        if len(e['returns'])!=config['eval_episodes'] or e['interactions']!=sum(e['lengths']):
            raise ValueError('evaluation counts mismatch')
        if len(e['outcomes'])!=config['eval_episodes'] or abs(sum(e['rates'].values())-1)>1e-12:
            raise ValueError('outcome counts mismatch')
    if raw['actor_updates']!=sum(u['actor_updates'] for u in raw['updates']):
        raise ValueError('actor update count mismatch')
    if raw['critic_updates']!=sum(u['critic_updates'] for u in raw['updates']):
        raise ValueError('critic update count mismatch')
    if sum(u['transitions'] for u in raw['updates'])+raw['unupdated_transitions']!=config['budget']:
        raise ValueError('updated/pending transition accounting mismatch')
    return raw


def run(protocol_path, output_dir, *, resume=False):
    protocol=json.loads(Path(protocol_path).read_text())
    root=Path(output_dir)
    previous_wall=0.
    if resume:
        if json.loads((root/'protocol.json').read_text())!=protocol:
            raise ValueError('resume requires the identical frozen protocol')
        if (root/'index.json').exists():
            previous_wall=json.loads((root/'index.json').read_text())['wall_seconds']
    else:
        root.mkdir(parents=True,exist_ok=False)
        write_json(root/'protocol.json',protocol)
        (root/'configs').mkdir();(root/'logs').mkdir()
    jobs=[]
    for seed in protocol['seeds']:
        for mode in protocol['methods']:
            cfg=protocol['configs'][mode]|{'seed':seed}
            path=root/'configs'/f'{mode}-seed{seed}.json'
            if path.exists():
                if json.loads(path.read_text())!=cfg:
                    raise ValueError('saved config differs from protocol')
            else:write_json(path,cfg)
            jobs.append((mode,seed,path,cfg))
    def job(item):
        mode,seed,config_path,cfg=item
        output=root/mode/f'seed{seed}'
        skipped=False
        try:
            if output.exists():
                if not resume:
                    raise FileExistsError(output)
                raw=audit_run(output,cfg,protocol['stages'])
                skipped=True
            else:
                with (root/'logs'/f'{mode}-seed{seed}.log').open('x') as log:
                    subprocess.run([sys.executable,'-m','lunarlander.train','--config',str(config_path),
                                    '--output-dir',str(output)],check=True,stdout=log,stderr=subprocess.STDOUT,
                        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
                raw=audit_run(output,cfg,protocol['stages'])
            result=dict(mode=mode,seed=seed,status='complete',skipped_completed=skipped,
                        final_mean_return=raw['evaluations'][-1]['mean_return'],
                        train_interactions=raw['train_interactions'],evaluation_interactions=raw['evaluation_interactions'])
        except Exception as error:
            result=dict(mode=mode,seed=seed,status='failed',failure=repr(error),
                        retained_directory=str(output),retry='New directory required; exact mid-run resume unavailable')
        print(json.dumps(result),flush=True)
        return result
    before=perf_counter();completed=[]
    with ThreadPoolExecutor(max_workers=protocol['workers']) as pool:
        for future in as_completed([pool.submit(job,item) for item in jobs]):
            completed.append(future.result())
            write_json(root/'index.json',dict(runs=sorted(completed,key=lambda x:(x['seed'],x['mode'])),
                wall_seconds=previous_wall+perf_counter()-before,previous_wall_seconds=previous_wall,
                wall_convention='Recorded active invocation time, including resumed audits; excludes idle gaps',
                workers=protocol['workers']))
    if any(r['status']!='complete' for r in completed):
        raise RuntimeError('failed runs retained; inspect index and logs without overwriting')
    return completed


def audit(root):
    root=Path(root)
    protocol=json.loads((root/'protocol.json').read_text())
    index=json.loads((root/'index.json').read_text())
    expected={(m,s) for m in protocol['methods'] for s in protocol['seeds']}
    if {(r['mode'],r['seed']) for r in index['runs'] if r['status']=='complete'}!=expected:
        raise ValueError('final comparison incomplete')
    for mode,seed in sorted(expected):
        audit_run(root/mode/f'seed{seed}',protocol['configs'][mode]|{'seed':seed},protocol['stages'])
    print(f'Validated {len(expected)} complete runs, budgets, frozen settings, outcomes, updates and checkpoints.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run');r.add_argument('protocol',type=Path)
    r.add_argument('--output-dir',type=Path,required=True);r.add_argument('--resume',action='store_true')
    a=sub.add_parser('audit');a.add_argument('root',type=Path)
    args=parser.parse_args()
    if args.command=='run':run(args.protocol,args.output_dir,resume=args.resume)
    else:audit(args.root)


if __name__=='__main__':main()
