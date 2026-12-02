"""Human-readable settings drawn from the saved protocol, never inferred."""
def actor_rate_label(cfg):
    return (f"{cfg['actor_lr']:g} -> 0 linear" if cfg.get('actor_lr_schedule')=='linear'
            else f"{cfg['actor_lr']:g} constant")


def setup_rows(p):
    configs=p['configs']
    keys=list(p['methods'])
    rows=[('Gamma',lambda c:f"{c['gamma']:g}"),
        ('GAE lambda',lambda c:'--' if c['mode']=='baseline' else f"{c['gae_lambda']:g}"),
        ('Environment streams',lambda c:str(c['num_envs'])),
        ('Packet',lambda c:f"{c['num_envs']} complete episodes" if c['mode']=='baseline' else f"{c['num_envs']} x {c['rollout_length']} transitions"),
        ('Actor learning rate',actor_rate_label),
        ('Critic learning rate',lambda c:f"{c['critic_lr']:g} constant"),
        ('Actor optimization',lambda c:f"<= {c['epochs']} epochs / minibatch {c['minibatch_size']}" if c['mode']=='ppo' else '1 full-packet step'),
        ('Critic optimization',lambda c:'1 step per PPO minibatch' if c['mode']=='ppo' else f"{c['critic_epochs']} full-packet steps"),
        ('Entropy coefficient',lambda c:f"{c['entropy_coefficient']:g}"),
        ('Advantage standardization',lambda c:'on' if c['advantage_normalization'] else 'off'),
        ('Gradient norm limit',lambda c:f"{c['max_grad_norm']:g}"),
        ('PPO clip / KL guard',lambda c:f"{c['clip_range']:g} / {c['target_kl']}" if c['mode']=='ppo' else '--'),
        ('Training budget',lambda c:f"{c['budget']:,}"),
        ('Device',lambda c:c['device']),
        ('Evaluation',lambda c:f"{c['eval_episodes']} stochastic; cap {c['eval_cap']}"),
        ('Actor/critic architecture',lambda c:'8 -> 64 -> 64; actor4 / critic1; tanh'),
        ('Actor weighting',lambda c:'uniform transition mean'),
        ('Training horizon',lambda c:'physical termination; no TimeLimit')]
    return keys,[(label,[fn(configs[k]) for k in keys]) for label,fn in rows]


def caption(p):
    b,g,q=(p['configs'][k] for k in ('baseline','gae','ppo'))
    return '\n'.join([
        f"All: gamma={b['gamma']:g}; separate64-64 tanh networks; uniform actor mean; advantage norm on; critic LR={b['critic_lr']:g}; grad norm<={b['max_grad_norm']:g}.",
        f"MC: {b['num_envs']} complete episodes/packet; actor LR {actor_rate_label(b)}; critic {b['critic_epochs']} steps; entropy={b['entropy_coefficient']:g}.",
        f"GAE: {g['num_envs']}x{g['rollout_length']} transitions; lambda={g['gae_lambda']:g}; actor LR {actor_rate_label(g)}; critic {g['critic_epochs']} steps; entropy={g['entropy_coefficient']:g}.",
        f"PPO: {q['num_envs']}x{q['rollout_length']}; lambda={q['gae_lambda']:g}; LR {actor_rate_label(q)}; mini={q['minibatch_size']}, epochs<={q['epochs']}; entropy={q['entropy_coefficient']:g}; clip={q['clip_range']:g}, KL={q['target_kl']}.",
        f"Device {b['device']}; seeds {','.join(map(str,p['seeds']))}; {b['budget']:,} train/seed; {b['eval_episodes']} stochastic evals/stage, cap{b['eval_cap']}; uncapped training. Joint changes, not isolated effects."])


def annotate(fig,p):
    width,height=fig.get_size_inches()
    fig.set_size_inches(width,height+1.35)
    fig.get_layout_engine().set(rect=(0,1.3/(height+1.35),1,1-1.3/(height+1.35)))
    fig.text(.012,.015,caption(p),fontsize=8.3,va='bottom',ha='left',linespacing=1.35)


def table(p,path):
    import matplotlib.pyplot as plt
    keys,rows=setup_rows(p)
    fig,ax=plt.subplots(figsize=(14,7.6),layout='constrained');ax.axis('off')
    cell_text=[[label,*values] for label,values in rows]
    t=ax.table(cellText=cell_text,colLabels=['Setting',*keys],loc='center',cellLoc='left',
               colWidths=[.22,.26,.26,.26])
    t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.65)
    ax.set_title(p.get('label','Saved setup')+'\nSettings from protocol.json; five seeds, same evaluation and budget',pad=16)
    fig.savefig(path,dpi=150,facecolor='white');plt.close(fig)
