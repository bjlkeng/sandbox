"""Rebuild the declared blog selection from retained caches; never train."""
import argparse
import hashlib
import json
from pathlib import Path
from recordings import load_recording, save_recording, export_gif
from recordings.__main__ import grid_fixture, renderer
from recordings.core import record_digest
from recordings.gallery import write_gallery
from recordings.gridworld import export_aggregate
from recordings.physical import from_explorer
from recordings.progress import export_progress


def build(output,*,cartpole_cache,cartpole_runs,lunar_cache,lunar_runs,device='cuda'):
    for cache,root in ((cartpole_cache,cartpole_runs),(lunar_cache,lunar_runs)):
        data=json.loads(Path(cache).read_text())
        for method in data['methods']:
            if not (Path(root)/method/'seed0'/'metrics.json').is_file():
                raise FileNotFoundError(f'missing original metrics: {method}/seed0/metrics.json')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    records_dir=output/'records';records_dir.mkdir();media=output/'media';media.mkdir()
    entries=[];selected=[];inventory=[]
    def add(record,path,clock,stage,note,settings=None):
        m=record.metadata
        entries.append(dict(environment=m['environment'],method=m['label'],clock=clock,stage=stage,
            title=f"{m['environment']} · {m['label']} · {stage}",path=str(path),note=note,settings=settings or m))
    for name in ('uniform','safe_route'):
        record=grid_fixture(name,device=device)
        source=records_dir/f'gridworld-{name}.json';save_recording(record,source)
        for clock in ('Episode time','Evaluation episode count'):
            path=media/f'gridworld-{name}-{"episode" if clock=="Episode time" else "aggregate"}.gif'
            if clock=='Episode time':export_gif(record,renderer(record),path,width=640,height=440,stride=1)
            else:export_aggregate(record,path)
            add(record,path,clock,'Fixed policy; no training','Seeds 0–63, in order. Episode movie uses seed 0. Grid seconds are a display convention. Aggregate holds remaining=8; denominator includes early-ended episodes.')
        if name=='safe_route':selected.extend([str(source.relative_to(output)),str(path.relative_to(output))])
        inventory.append(dict(file=str(source.relative_to(output)),sha256=record_digest(record)))
    for environment,cache,root in (('CartPole-v1',cartpole_cache,cartpole_runs),('LunarLander-v3',lunar_cache,lunar_runs)):
        cache=Path(cache);root=Path(root);data=json.loads(cache.read_text());groups={};tag=environment.split('-')[0].lower()
        cache_sha=hashlib.sha256(cache.read_bytes()).hexdigest()
        for method in data['methods']:
            metrics=root/method/'seed0'/'metrics.json';run=json.loads(metrics.read_text());groups[method]=[]
            stages=sorted(int(s) for s in data['traces'][method]['0'])
            for index,stage in enumerate(stages):
                record=from_explorer(data,environment,method,0,stage,run=run)
                record.metadata['sources']=dict(trajectory_cache=dict(file=cache.name,sha256=cache_sha),
                    run_metrics=dict(file=f'{method}/seed0/metrics.json',sha256=hashlib.sha256(metrics.read_bytes()).hexdigest()))
                filename=f'{tag}-{method}-{stage}.json';source=records_dir/filename;save_recording(record,source)
                groups[method].append(record);inventory.append(dict(file=str(source.relative_to(output)),sha256=record_digest(record)))
                if index not in (0,len(stages)-1):continue
                path=media/f'{tag}-{method}-{stage}.gif';export_gif(record,renderer(record),path,width=480,height=320,stride=4)
                add(record,path,'Episode time',f'{stage:,} interactions',
                    'Training seed 0; predetermined evaluation example 0. Original stochastic action/reset streams. Real episode time at 1×; stride 4; final state held 400ms. Both first examples remain in the JSON. Full settings below.')
                contrasts=('full_return','ppo') if tag=='cartpole' else ('baseline','ppo')
                if index==len(stages)-1 and method in contrasts:
                    selected.extend([str(source.relative_to(output)),str(path.relative_to(output))])
        path=media/f'{tag}-progress.gif';manifest=export_progress(groups,path)
        selected.append(str(path.relative_to(output)))
        first=next(iter(groups.values()))[0]
        add(first,path,'Training interactions','All saved stages',
            'Two predetermined evaluation episodes per method and checkpoint, training seed 0. Fixed bins/color scale/return axis; longer episodes contribute more decision states. Dots are examples, not a confidence interval. Presentation delay: 1s per real checkpoint.',
            dict(clock=manifest['clock'],stages=manifest['stages'],algorithms={k:v[0].metadata for k,v in groups.items()}))
        entries[-1]['method']='All algorithms'
        entries[-1]['title']=f'{environment} · All algorithms · All saved stages'
    write_gallery(entries,output/'gallery.html')
    summaries=[dict(metadata=r.metadata,recording_sha256=record_digest(r),
        episodes=[dict(seed=e.seed,length=e.length,return_=e.return_,outcome=e.outcome,terminated=e.terminated,truncated=e.truncated) for e in r.episodes])
        for r in (load_recording(output/item['file']) for item in inventory)]
    manifest=dict(schema_version=1,summaries=summaries,selection='Predeclared: training seed 0, episode example 0; initial/final individual clips and every saved matched checkpoint for progress. All methods, no best-seed selection. Gridworld fixtures use seeds 0–63.',
        no_training=True,device_for_gridworld_capture=device,clips=len(entries),selected=selected,records=inventory,
        media=[dict(file=str(p.relative_to(output)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(media.glob('*.gif'))])
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    for name in ('cartpole-cache','cartpole-runs','lunar-cache','lunar-runs'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');args=p.parse_args(argv)
    manifest=build(args.output,cartpole_cache=args.cartpole_cache,cartpole_runs=args.cartpole_runs,
                   lunar_cache=args.lunar_cache,lunar_runs=args.lunar_runs,device=args.device)
    print(f"{manifest['clips']} GIFs; gallery {args.output/'gallery.html'}")


if __name__=='__main__':main()
