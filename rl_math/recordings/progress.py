"""Aggregate snapshot distributions at genuinely matched training interactions."""
import math
import numpy as np
from matplotlib.figure import Figure
from recordings.core import record_digest
from recordings.gif import write_frames, _duration
from recordings.gridworld import _image, occupancy


def aligned_snapshots(groups):
    """Reject missing stages, mixed tasks/seeds/settings or invented fixture time."""
    if not groups or any(not records for records in groups.values()):raise ValueError('nonempty algorithm groups required')
    aligned={};reference=None
    for method,records in groups.items():
        for record in records:
            record.validate()
            if record.metadata['snapshot_kind']!='checkpoint':raise ValueError('training progress requires genuine checkpoint metadata')
            if record.metadata['algorithm']!=method:raise ValueError('algorithm group differs from recording')
        rows=sorted(records,key=lambda r:r.metadata['train_interactions'])
        stages=[r.metadata['train_interactions'] for r in rows]
        if len(stages)!=len(set(stages)):raise ValueError('one snapshot per method/training stage required')
        for r in rows:
            m=r.metadata
            signature=(m['environment'],m['environment_settings'],m['training_seed'],m['evaluation'],
                       [e.seed for e in r.episodes],r.overlays.get('remaining'),m['timestep_seconds'],
                       m['versions'].get('gymnasium'),m['versions'].get('box2d'))
            if reference is None:reference=(stages,signature)
            if stages!=reference[0] or signature!=reference[1]:
                raise ValueError('algorithms must match stages, environment, training/evaluation seeds, settings and horizon exactly')
        aligned[method]=rows
    return reference[0],aligned


def _samples(record):
    env=record.metadata['environment']
    if env=='CartPole-v1':
        rows=[s['observation'] for e in record.episodes for s in e.states[:-1]]
        a=np.array(rows);return a[:,2],a[:,3],('Pole angle (rad)','Angular velocity (rad/s)')
    if env=='LunarLander-v3':
        a=np.array([s['poses'] for e in record.episodes for s in e.states[:-1]])
        return a[:,0],a[:,1],('Lander x (Box2D units)','Height (Box2D units)')
    raise ValueError('unsupported physical environment')


def distribution(record,*,bounds=None,bins=16):
    """Physical: pooled decision-state occupancy, weighted by episode length.

    Gridworld: one fixed remaining horizon, normalized by ALL evaluation episodes.
    The statistics explicitly distinguish these denominators; no mean positions.
    """
    record.validate()
    if record.metadata['environment']=='Gridworld':
        stats=occupancy(record);layout=record.metadata['environment_settings']['layout']
        return dict(matrix=stats['fraction'],samples=stats['observed'],denominator=stats['denominator'],
                    ended_before=stats['ended_before'],bounds=[[-.5,len(layout[0])-.5],[-.5,len(layout)-.5]],
                    labels=['Column','Row'],weighting=f"All episodes at remaining={stats['remaining']}")
    x,y,labels=_samples(record)
    if type(bins) is not int or bins<2:raise ValueError('at least two histogram bins required')
    if bounds is None:
        bounds=[]
        for a in (x,y):
            lo,hi=float(a.min()),float(a.max());pad=max((hi-lo)*.02,1e-4)
            bounds.append([lo-pad,hi+pad])
    counts,_,_=np.histogram2d(x,y,bins=bins,range=bounds)
    if counts.sum()!=len(x):raise ValueError('histogram bounds must include every recorded decision state')
    return dict(matrix=(counts/len(x)).T.tolist(),samples=len(x),denominator=len(x),
                bounds=bounds,labels=list(labels),weighting='Pooled decision states; longer episodes contribute more')


def export_progress(groups,path,*,width=960,height=720,frame_ms=1000,bins=16):
    stages,groups=aligned_snapshots(groups)
    first=next(iter(groups.values()))[0];environment=first.metadata['environment']
    if width<640 or height<360:raise ValueError('progress drawings need at least640x360 pixels')
    bounds=None
    if environment!='Gridworld':
        samples=[_samples(r)[:2] for rows in groups.values() for r in rows]
        bounds=[]
        for i in range(2):
            lo=min(float(s[i].min()) for s in samples);hi=max(float(s[i].max()) for s in samples)
            pad=max((hi-lo)*.02,1e-4);bounds.append([lo-pad,hi+pad])
    summaries={method:[distribution(r,bounds=bounds,bins=bins) for r in records] for method,records in groups.items()}
    vmax=max(1e-6,max(float(np.max(d['matrix'])) for rows in summaries.values() for d in rows))
    all_returns=[e.return_ for records in groups.values() for r in records for e in r.episodes]
    low,high=min(0.,min(all_returns)),max(0.,max(all_returns));pad=max(1.,(high-low)*.05)
    n=len(groups);cols=2 if n+1<=4 else 3;rows=math.ceil((n+1)/cols);frames=[]
    for index,stage in enumerate(stages):
        fig=Figure(figsize=(width/100,height/100),dpi=100,layout='constrained',facecolor='white')
        axes=fig.subplots(rows,cols,squeeze=False).flatten();hist_axes=[];means=[];labels=[]
        for ax,(method,records) in zip(axes,groups.items()):
            record=records[index];stats=summaries[method][index];matrix=np.array(stats['matrix'])
            b=stats['bounds'];origin='upper' if environment=='Gridworld' else 'lower'
            extent=[*b[0],b[1][1],b[1][0]] if origin=='upper' else [*b[0],*b[1]]
            image=ax.imshow(matrix,extent=extent,origin=origin,cmap='viridis',vmin=0,vmax=vmax,aspect='auto')
            label=record.metadata['label'];returns=[e.return_ for e in record.episodes]
            means.append(float(np.mean(returns)));labels.append(label)
            work=record.metadata.get('update_counts',{}).get('actor_updates')
            ax.set_title(f"{label}\n{len(returns)} examples; mean {means[-1]:.1f}"+(f'\nactor optimizer steps {work}' if work is not None else ''),fontsize=8)
            ax.set_xlabel(stats['labels'][0],fontsize=8);ax.set_ylabel(stats['labels'][1],fontsize=8)
            ax.tick_params(labelsize=7);hist_axes.append(ax)
        ax=axes[n];ax.bar(range(n),means,color='#64748b',alpha=.65)
        for i,records in enumerate(groups.values()):
            returns=[e.return_ for e in records[index].episodes]
            ax.scatter(np.full(len(returns),i),returns,color='#ee7733',s=10,zorder=3)
        ax.set_xticks(range(n),labels,rotation=30,ha='right',fontsize=7)
        ax.set_ylim(low-pad,high+pad)
        ax.set_ylabel('Recorded episode return',fontsize=8);ax.set_title('Dots = examples; bars = means',fontsize=9)
        ax.tick_params(axis='y',labelsize=7);ax.grid(axis='y',alpha=.15)
        for ax in axes[n+1:]:ax.set_visible(False)
        fig.colorbar(image,ax=hist_axes,fraction=.025,label='Recorded occupancy fraction (fixed scale)')
        fig.suptitle(f'{environment}: after {stage:,} training interactions\nMatched training/evaluation seeds and genuine checkpoint stages; no interpolated policies',fontsize=11)
        footnote=('Fixed remaining-horizon cell fractions / all episodes.' if environment=='Gridworld' else
                  'Occupancy pools recorded decision states; longer episodes contribute more. Fixed bins/scale across all stages.')
        fig.supxlabel(footnote+'\nPredetermined examples only, not the full multi-seed study or a confidence interval.',fontsize=8)
        frames.append(_image(fig,(width,height)))
    provenance={method:[dict(metadata=r.metadata,recording_sha256=record_digest(r)) for r in records] for method,records in groups.items()}
    return write_frames(frames,[_duration(frame_ms)]*len(frames),path,
        dict(clock='training_interactions',stages=stages,groups=provenance,statistics=summaries,
             timing='Presentation delay per genuine checkpoint; distinct from episode time or training wall time.'))
