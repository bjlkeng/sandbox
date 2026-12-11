"""Shared labels; environment adapters own their geometry and units."""
import textwrap
from PIL import Image, ImageDraw, ImageFont


def canvas(record, episode, index, size):
    width,height=size
    if width<320 or height<240:
        raise ValueError('physical episode drawings need at least320x240 pixels')
    image=Image.new('RGB',size,'#f8fafc');draw=ImageDraw.Draw(image)
    font=ImageFont.load_default(size=12 if width>=480 else 10)
    m=record.metadata;e=record.episodes[episode]
    snapshot=(f"train {m['train_interactions']:,}" if m['snapshot_kind']=='checkpoint' else 'frozen policy; no training')
    labels=[f"{m['environment']} | {m['algorithm']} | {snapshot}",
            f"eval seed {e.seed} | episode step {index}/{e.length} | {index*m['timestep_seconds']:.2f}s"]
    y=7
    columns=max(25,int(width/(7 if width>=480 else 6))-2)
    for label in labels:
        for line in textwrap.wrap(label,width=columns):
            draw.text((8,y),line,fill='#18212d',font=font);y+=15
    cfg=m['algorithm_settings'];settings=[]
    names={'gamma':'gamma','gae_lambda':'lambda','actor_lr':'actor LR','entropy_coefficient':'entropy'}
    for key in names:
        if key=='gae_lambda' and m['algorithm'] not in ('gae','ppo'):continue
        if key in cfg:
            value=f'{cfg[key]:g}'
            label=names[key]
            if key=='actor_lr' and cfg.get('actor_lr_schedule')=='linear':
                label+='0';value+=' linear->0'
            settings.append(f'{label}={value}')
    if 'rollout_length' in cfg and m['algorithm'] in ('gae','ppo'):
        settings.append(f"packet {cfg.get('num_envs',1)}x{cfg['rollout_length']}")
    elif 'num_envs' in cfg and m['algorithm']=='baseline':settings.append(f"{cfg['num_envs']} complete episodes")
    footer_lines=textwrap.wrap('; '.join(settings) or m['label'],width=columns)[:2]
    bottom=height-24-15*len(footer_lines)
    cumulative=e.render_data.get('cumulative_rewards')
    observed=cumulative[index] if cumulative is not None else sum(e.rewards[:index])
    status=e.outcome if index==e.length else 'in progress'
    draw.text((8,bottom),f'return {observed:.1f} / {e.return_:.1f} total | {status}',fill='#18212d',font=font)
    for i,line in enumerate(footer_lines):draw.text((8,bottom+17+15*i),line,fill='#526073',font=font)
    return image,draw,(8,y+8,width-8,bottom-8),font
