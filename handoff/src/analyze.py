"""Descriptive seed-block bootstrap summaries and figures; no significance tests."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'; FIG=OUT/'figures'; TAB=OUT/'tables'
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
cfg=yaml.safe_load((ROOT/'config.yaml').read_text())
ep=pd.read_csv(OUT/'episodes.csv'); branches=pd.read_csv(OUT/'branches.csv'); tr=pd.read_parquet(OUT/'transitions.parquet')
agents=cfg['agents']; seeds=cfg['reset_seeds']; rng=np.random.default_rng(cfg['bootstrap_seed'])
# One shared draw matrix for every statistic: each resampled index selects a whole reset-seed block.
draws=rng.integers(0,len(seeds),size=(cfg['bootstrap_resamples'],len(seeds)))

def stats(values):
    arr=np.asarray(values,dtype=float)
    assert len(arr)==len(seeds)
    means=arr[draws].mean(axis=1)
    low,high=np.percentile(means,[2.5,97.5])
    return dict(n=len(arr),mean=arr.mean(),sd=arr.std(ddof=1),ci_low=low,ci_high=high)

stand=ep.pivot(index='seed',columns='checkpoint_id',values='episode_return').reindex(seeds)
stand['sac_b_minus_sac_a']=stand[agents[1]]-stand[agents[0]]
stand.to_csv(TAB/'standalone_seed_returns.csv')
pd.DataFrame([dict(quantity=c,**stats(stand[c])) for c in stand.columns]).to_csv(TAB/'standalone_summary.csv',index=False)
summary=[]
for t in cfg['handoff_steps']:
    for donor in agents:
      for recipient in agents:
        subset=branches[(branches.handoff_t==t)&(branches.donor_id==donor)&(branches.recipient_id==recipient)].set_index('reset_seed').reindex(seeds)
        for metric in ['continuation_return','paired_difference']:
          summary.append(dict(handoff_t=t,donor=donor,recipient=recipient,metric=metric,**stats(subset[metric])))
summary=pd.DataFrame(summary); summary.to_csv(TAB/'branch_summary.csv',index=False)
for t in cfg['handoff_steps']:
  for metric,label in [('continuation_return','Mean continuation return'),('paired_difference','Mean paired difference')]:
    data=summary[(summary.handoff_t==t)&(summary.metric==metric)].pivot(index='donor',columns='recipient',values='mean').reindex(index=agents,columns=agents)
    data.to_csv(TAB/f'{metric}_t{t}.csv')
    fig,ax=plt.subplots(figsize=(5.4,4.3)); im=ax.imshow(data.values,cmap='coolwarm',aspect='auto')
    for i in range(len(agents)):
      for j in range(len(agents)): ax.text(j,i,f'{data.iloc[i,j]:.2f}',ha='center',va='center',color='black',fontsize=12)
    ax.set_xticks(range(len(agents)),agents); ax.set_yticks(range(len(agents)),agents)
    ax.set_xlabel('Recipient'); ax.set_ylabel('Donor'); ax.set_title(f'{label}, handoff after step {t}')
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(FIG/f'{metric}_t{t}.png',dpi=160); plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(11,8),sharey='row')
for i,t in enumerate(cfg['handoff_steps']):
 for j,donor in enumerate(agents):
    ax=axes[i,j]
    for seed in seeds:
      subset=branches[(branches.handoff_t==t)&(branches.donor_id==donor)&(branches.reset_seed==seed)].set_index('recipient_id').reindex(agents)
      ax.plot(range(len(agents)),subset['continuation_return'],marker='o',alpha=0.65,label=f'seed {seed}')
    ax.set_xticks(range(len(agents)),agents); ax.set_title(f'donor {donor}, handoff {t}')
    ax.set_xlabel('Recipient'); ax.set_ylabel('Continuation return')
axes[0,1].legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8)
fig.tight_layout(); fig.savefig(FIG/'seed_paired_continuations.png',dpi=160); plt.close(fig)

for seed in [0,1]:
 for donor in agents:
  for t in cfg['handoff_steps']:
    base=tr[tr.trajectory_id==f'episode-{donor}-seed{seed:02d}'].sort_values('step')
    fig,axes=plt.subplots(4,1,figsize=(11,9),sharex=True)
    for ax,col,label in zip(axes,['theta_before','theta_dot_before','env_action','reward'],['theta','theta_dot','environment action','reward']):
      get=lambda frame: frame[col].map(lambda x:x[0]) if col=='env_action' else frame[col]
      ax.plot(base.step,get(base),label='original donor',color='black',linewidth=1.2)
      for recipient in agents:
        branch=tr[tr.trajectory_id==f'branch-{donor}-seed{seed:02d}-t{t}-to-{recipient}'].sort_values('step')
        ax.plot(branch.step,get(branch),label=f'restored → {recipient}',alpha=0.7,linestyle='--')
      ax.axvline(t,color='grey',linestyle=':',linewidth=1); ax.set_ylabel(label)
    axes[0].legend(loc='upper right',fontsize=8); axes[-1].set_xlabel('Step')
    fig.suptitle(f'Seed {seed}, donor {donor}, handoff after step {t}'); fig.tight_layout()
    fig.savefig(FIG/f'trace_seed{seed}_{donor}_t{t}.png',dpi=130); plt.close(fig)
print('Saved tables, 4 heatmaps, paired seed plot and 8 trace plots')
