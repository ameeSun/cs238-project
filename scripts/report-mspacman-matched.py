"""Present the prospective capability assessment and conditional confirmation."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def ci(r):
    return f"{r['mean']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assessment',type=Path,default=Path('data/mspacman-capability-assessment'))
    p.add_argument('--confirmation',type=Path)
    args=p.parse_args()
    a=read(args.assessment/'statistics.json');am=read(args.assessment/'run.json')
    gap=a['solo_gap_seed0_minus_seed1'];margin=a['margin']
    lines=['# MsPacman: shared control after capability assessment','',
        'This follow-up tests the fixed modern-DQN seed-0/seed-1 pair. The pair was chosen after the earlier switching pilot; both new stages were locally frozen before fresh outcomes. No training or checkpoint reselection was performed. Earlier scores are excluded from these estimates.','',
        '## Capability assessment','',
        f"The fresh assessment contains {a['episodes']} full games on {a['seed_blocks']} common seeds. Capability is expected unclipped full-game return under the declared protocol. The fixed tolerance is ±{margin:.0f} points, 10% of a 4000-point reference; it does not imply identical local skills or behavior.",'',
        '| Policy | Episodes | Mean return [pointwise 95% interval] | Mean decisions |',
        '|---|---:|---:|---:|']
    for name,r in a['conditions'].items():
        lines.append(f"| {name} | {r['episodes']} | {r['mean']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | {r['mean_decisions']:.1f} |")
    lines += ['',f"Seed0 minus seed1: **{ci(gap)} points**, using a paired 95% percentile-bootstrap interval.",'',
        f"Assessment verdict: **{a['solo_gap_verdict']}**. The gate requires the entire nondegenerate interval strictly inside (-{margin:.0f}, +{margin:.0f}). This 95% criterion is conservative relative to a conventional 90% TOST interval criterion; bootstrap coverage remains approximate.",'',
        '![Capability gap and fixed equivalence margins](../'+str(args.assessment/'equivalence.png')+')','']
    if a['gate_passed']:
        clearance=min(gap['ci_low']+margin,margin-gap['ci_high'])
        lines += [f"The interval clears the nearest equivalence boundary by **{clearance:.2f} points**. The verdict applies to the chosen tolerance.",'']
        if not (-200<gap['ci_low']<=gap['ci_high']<200):
            lines += ['The assessment does not establish equivalence within a tighter ±200-point margin. This sensitivity statement does not change the predefined gate.','']
        if gap['ci_high']<0 or gap['ci_low']>0:
            lines += ['The interval also excludes zero: statistical evidence of a nonzero mean difference can coexist with equivalence within a wider practical tolerance.','']
    if not a['gate_passed']:
        if args.confirmation:raise ValueError('Cannot report conditional confirmation after a failed gate')
        lines += ['The capability gate did not pass. The conditional switching experiment was not run. An inconclusive gate does not establish equal capability or a meaningful capability difference. The sample size and margin were not changed.','']
    elif args.confirmation is None:
        lines += ['The capability gate passed for mean full-game return within the declared tolerance. The conditional confirmation is pending; this assessment supplies no new switching-effect estimate.','']
    else:
        f=read(args.confirmation/'statistics.json');fm=read(args.confirmation/'run.json')
        if am['plan_sha256']!=fm['plan_sha256']:raise ValueError('Stages belong to different freezes')
        import hashlib
        for name,h in fm['assessment_gate_hashes'].items():
            if hashlib.sha256((args.assessment/name).read_bytes()).hexdigest()!=h:raise ValueError('Assessment changed after confirmation gate')
        lines += ['## Independent switching confirmation','',
            f"Confirmation contains {f['episodes']} games on {f['seed_blocks']} fresh blocks: both solos and periodic switching at K=1 and K=100. The schedules start with the same policy within each seed block and balance starting agents 50/50. All assigned episodes are retained.",'',
            '| Condition | Mean return [pointwise 95% interval] | Mean decisions | Reward / 1000 decisions | Episodes with handoffs |',
            '|---|---:|---:|---:|---:|']
        for name,r in f['conditions'].items():
            lines.append(f"| {name} | {r['mean']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | {r['mean_decisions']:.1f} | {r['reward_per_1000_decisions']:.1f} | {r['handoff_episodes']}/{r['episodes']} |")
        lines += ['','The five comparisons below form one prespecified family. Intervals use 100000 common seed-block bootstrap draws and Bonferroni alpha=.05/5 (99% marginal intervals; approximate 95% family coverage). Positive differences favor the first named condition.','',
            '| Contrast | Mean difference [family-adjusted interval] | Supported direction |','|---|---:|---|']
        for r in f['primary_contrasts']:
            e=r['effect'];direction='Increase' if e['ci_low']>0 else 'Decrease' if e['ci_high']<0 else 'Unresolved'
            lines.append(f"| {r['name']} | {ci(e)} | {direction} |")
        lines += ['','![Primary switching and frequency effects](../'+str(args.confirmation/'primary-effects.png')+')','',
            '![Switching returns and solo references](../'+str(args.confirmation/'switching-frequency.png')+')','']
        for k in (1,100):
            effects=[r['effect'] for r in f['primary_contrasts'] if r.get('interval')==k]
            verdict='lower than both solos' if all(e['ci_high']<0 for e in effects) else 'higher than both solos' if all(e['ci_low']>0 for e in effects) else 'unresolved relative to both solos jointly'
            lines += [f"**K={k}: {verdict}.**",'']
        solo_effects=[r['effect'] for r in f['primary_contrasts'] if r['kind']=='switching_minus_solo']
        if all(e['ci_high']<0 for e in solo_effects):
            lines[4:4]=['**Main finding:** the pair met the predefined ±400-point capability-equivalence criterion, narrowly, and both switching schedules subsequently scored below both constituent solos on independent fresh episodes under the five-comparison adjusted analysis. Comparable standalone mean returns did not ensure good shared-control performance for this pair.','']
            weaker=min(f['conditions']['solo-'+agent]['mean'] for agent in ('seed0','seed1'))
            losses=[100*(1-f['conditions'][f'periodic-seed0-seed1-K{k}']['mean']/weaker) for k in (1,100)]
            lines += [f"Relative to the lower-scoring solo mean in confirmation, the observed reductions were {losses[0]:.1f}% at K1 and {losses[1]:.1f}% at K100. These are descriptive ratios; the primary inferential results are the paired raw-score contrasts above.",'']
        frequency=next(r['effect'] for r in f['primary_contrasts'] if r['kind']=='frequency')
        verdict='higher' if frequency['ci_low']>0 else 'lower' if frequency['ci_high']<0 else 'not resolved as different'
        lines += [f"K1 is **{verdict}** relative to K100 under the same adjusted family. An unresolved interval is not evidence of equivalence.",'',
            f"The confirmation solo gap is {ci(f['solo_gap_seed0_minus_seed1'])} points (descriptive 95% interval). This fresh estimate is reported transparently and does not retroactively alter assessment eligibility or sample counts.",'']
    lines += ['## Verification and interpretation','']
    for label,root,meta in [('Assessment',args.assessment,am)]+([('Confirmation',args.confirmation,fm)] if args.confirmation else []):
        audit=read(root/'trace-audit.json')
        lines += [f"{label}: independent audit passed {audit['episodes']} episodes / {audit['decisions']:,} decisions, including {audit['shared_observations']:,} shared-input samples. All {audit['identical_copy_comparisons']} copy comparisons and {audit['snapshot_replays']} snapshot replays passed. Runtime including setup/controls: {meta['elapsed_seconds']/60:.2f} minutes with two isolated workers.",'']
    lines += ['The passing criterion concerns mean full-game performance within ±400 points under epsilon=.001, sticky-action probability .25, action repetition of four and a limit of108000 emulator frames. Handoffs retain the same environment, observation stack and clock. Rewards are unclipped. No automatic serving or life-loss reset is added.','',
        'A confirmed switching loss after a passing capability gate supports the conclusion that comparable standalone returns do not guarantee good shared-control performance for this pair. It does not establish memorization, missing training states, equal statewise ability, a particular behavioral mechanism, or a population-level property of RL agents. The practical tolerance is a design choice. Individual episodes and agent pairs across this project are not independent training-run replications.','',
        '[Frozen protocol](mspacman-matched-protocol.md) · [Joint plan](../configs/mspacman-matched-plan.json) · [Configuration](../configs/mspacman-matched.json)','',
        '## Reproduction','',
        'Numerical reproduction requires NumPy but no ROMs or checkpoints. Use new output directories:','',
        '```sh','python -m switching.mspacman_matched analyze \\','  --source data/mspacman-capability-assessment \\','  --output results/mspacman-assessment-reproduced','```','']
    if args.confirmation:
        lines += ['```sh','python -m switching.mspacman_matched analyze \\','  --source data/mspacman-capability-confirmation \\','  --output results/mspacman-confirmation-reproduced','```','']
    lines += ['For real-ALE collection use the original-dependency Docker environment in [the MsPacman reproduction guide](mspacman-reproduction.md), replacing the module with switching.mspacman_matched, the plan with configs/mspacman-matched-plan.json, and adding --stage assessment or --stage confirmation. Confirmation automatically checks the completed audited assessment gate. Each stage requires a new raw output directory. It refreshes its own compact data directory, so use a separate working copy when repeating published collections.','',
        'The independent raw-trace check remains scripts/audit-mspacman-pilot.py with the corresponding raw --source and compact --output. Raw traces, weights and licensed ROMs are excluded from Git. Numerical reproduction does not repeat emulator auditing. Pretrained agents: supplied [`gogianu2022agents` entry](citation.bib).','']
    Path('docs/mspacman-matched-report.md').write_text('\n'.join(lines))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.5,2.8),constrained_layout=True)
    ax.axvspan(-margin,margin,color='#cbe9d4',alpha=.6,label='Fixed equivalence region')
    ax.axvline(0,color='gray',linewidth=.8)
    ax.hlines(0,gap['ci_low'],gap['ci_high'],color='#24738a',linewidth=2)
    ax.plot(gap['mean'],0,'o',color='#24738a');ax.set_yticks([0],['seed0 − seed1'])
    ax.set_xlabel('Mean full-game return difference; paired 95% bootstrap interval')
    extent=max(margin*1.3,abs(gap['ci_low'])*1.15,abs(gap['ci_high'])*1.15)
    ax.set_xlim(-extent,extent);ax.set_ylim(-.5,.5)
    ax.set_title(f"Fresh capability assessment: {a['seed_blocks']} paired seeds")
    ax.legend(fontsize=8,loc='upper left')
    for ext in ('png','pdf'):fig.savefig(args.assessment/('equivalence.'+ext),dpi=180)
    plt.close(fig)
    if args.confirmation:
        fig,ax=plt.subplots(figsize=(8,4.4),constrained_layout=True)
        labels=[]
        for i,r in enumerate(f['primary_contrasts']):
            e=r['effect'];ax.hlines(i,e['ci_low'],e['ci_high'],color='#24738a');ax.plot(e['mean'],i,'o',color='#24738a');labels.append(r['name'])
        ax.set_yticks(range(len(labels)),labels);ax.axvline(0,color='black',linewidth=.8)
        ax.set_xlabel('Return difference; five-comparison adjusted intervals')
        ax.set_title('MsPacman 0–1: fresh gated shared-control confirmation');ax.grid(axis='x',alpha=.2)
        for ext in ('png','pdf'):fig.savefig(args.confirmation/('primary-effects.'+ext),dpi=180)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
        points=[f['conditions'][f'periodic-seed0-seed1-K{k}'] for k in (1,100)]
        ax.plot([1,100],[r['mean'] for r in points],'o-',color='#24738a',label='Switching')
        for k,r in zip((1,100),points):ax.vlines(k,r['ci_low'],r['ci_high'],color='#24738a')
        for agent,color in [('seed0','#b35806'),('seed1','#76529b')]:
            r=f['conditions']['solo-'+agent];ax.axhline(r['mean'],linestyle='--',color=color,label=agent+' solo')
        ax.set_xscale('log');ax.set_xticks([1,100],['1','100']);ax.set_xlabel('Decisions per control block, K')
        ax.set_ylabel('Mean unclipped full-game return');ax.set_title('Fresh confirmation: pointwise 95% return intervals')
        ax.legend();ax.grid(axis='y',alpha=.2)
        for ext in ('png','pdf'):fig.savefig(args.confirmation/('switching-frequency.'+ext),dpi=180)
        plt.close(fig)
    print('docs/mspacman-matched-report.md')


if __name__=='__main__':main()
