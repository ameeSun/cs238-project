"""Present frozen MsPacman pilot outcomes without treating diagnostics as causes."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path


def interval(r):
    return f"{r['mean']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    args=p.parse_args()
    stats=json.loads((args.bundle/"statistics.json").read_text())
    meta=json.loads((args.bundle/"run.json").read_text());c=meta["configuration"]
    calibration=stats["stage"]=="calibration"
    report=Path("docs")/("mspacman-calibration-report.md" if calibration else "mspacman-switching-pilot-report.md")
    title="MsPacman solo calibration" if calibration else "MsPacman focused switching pilot"
    lines=["# "+title,"",
        "This evaluates published frozen modern-DQN policies under the original ALEModern settings. It performs no RL training and establishes neither equal skill nor a general property of policy switching.","",
        "| Condition | Episodes | Mean return [pointwise 95% interval] | Mean decisions | Reward / 1000 decisions | Frame caps | Handoff exposure |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    if not calibration:
        findings=[]
        if all(r["k1_minus_k100"]["ci_low"]<=0<=r["k1_minus_k100"]["ci_high"] for r in stats["direct_comparisons"]):
            findings += ["The central comparison does not resolve a frequency effect for any pair: every adjusted K1 minus K100 interval includes zero. This does not establish that the frequencies are equivalent.",""]
        if all(r["pointwise"]["ci_high"]<0 for r in stats["secondary_solo_comparisons"]):
            findings += ["Both switching schedules produced lower observed mean returns than each constituent solo for every pair. All secondary switching-minus-solo pointwise intervals lie below zero. This is substantial descriptive evidence of a switching loss in this cohort; the solo contrasts were not specified as an adjusted joint confirmatory test. The experiment does not establish the mechanism or equal standalone skill.",""]
        lines[4:4]=findings
    for name,r in stats["conditions"].items():
        lines.append(f"| {name} | {r['episodes']} | {interval(r)} | {r['mean_decisions']:.1f} | {r['reward_per_1000_decisions']:.1f} | {r['frame_cap_episodes']} | {r['handoff_episodes']} |")
    if calibration:
        lines += ["","## Operational readiness","",
            "| Agent | Median | Positive episodes | Reach decision 250 | Passes screen |","|---|---:|---:|---:|---|"]
        for a in c["agents"]:
            r=stats["conditions"]["solo-"+a]
            lines.append(f"| {a} | {r['median']:.0f} | {r['positive']}/25 | {r['reach250']}/25 | {r['usable']} |")
        lines += ["","Passing requires median >=1000, at least20 positive episodes and at least20 episodes reaching decision250. These predeclared thresholds screen for task engagement and handoff exposure, not expertise, matching or equivalence.","",
            "Passing agents: "+(", ".join(stats["ready_agents"]) if stats["ready_agents"] else "none")+".","",
            "A separate fresh-seed switching stage is allowed only with at least two passing agents and must include all passing pairs. Calibration scores are excluded from switching-effect estimates.","",
            "![Solo calibration means and pointwise intervals](../"+str(args.bundle/"solo-baselines.png")+")",""]
    else:
        lines += ["","## Central pilot comparison","",
            "Positive differences favor every-decision switching. Intervals use common seed-block resampling and Bonferroni adjustment across the selected pairs; every pair shares the same bootstrap draws. A constant-sample bootstrap interval does not establish population certainty.","",
            "| Pair | K1 − K100 return [pair-family adjusted interval] | Interpretation |","|---|---:|---|"]
        for item in stats["direct_comparisons"]:
            r=item["k1_minus_k100"]
            sign="constant observed differences; interval degenerate" if r["constant"] else "K1 higher" if r["ci_low"]>0 else "K1 lower" if r["ci_high"]<0 else "direction unresolved"
            lines.append(f"| {'–'.join(item['pair'])} | {interval(r)} | {sign} |")
        lines += ["","![Direct frequency effects with adjusted intervals](../"+str(args.bundle/"direct-frequency-effects.png")+")","",
            "![Switching returns and constituent solo means](../"+str(args.bundle/"switching-frequency.png")+")","",
            "This is a small, prospective pilot with 20 environment-seed blocks, not a large confirmatory study. Both schedules start with the same agent within each block, with ten starts per member. All episodes are retained, including any ending before a handoff. A zero-containing interval is inconclusive, not evidence of equivalence.","",
            "## Secondary solo references","",
            "| Pair | K | Solo reference | Switching − solo [pointwise95% interval] |","|---|---:|---|---:|"]
        for item in stats["secondary_solo_comparisons"]:
            lines.append(f"| {'–'.join(item['pair'])} | {item['interval']} | {item['baseline']} | {interval(item['pointwise'])} |")
        lines += ["","These secondary intervals are pointwise and descriptive; they are not an adjusted joint test against both solos. The original solo and switching policies need not have equal ability. Pairs share policies and seed blocks and must not be counted as independent training-run replications.",""]
    diagnostics=args.bundle/"diagnostic-episodes.jsonl"
    if diagnostics.exists():
        data=[json.loads(l) for l in diagnostics.read_text().splitlines()]
        lines += ["## Descriptive action diagnostics","",
            "The three greedy policies receive the same shared observation stack at each logged sample, every37 decisions. Policy indices are translated through the nine-action MsPacman mapping before computing opposing directions. These are requested directions, not validated actual route reversals or collision causes.","",
            "| Condition | Requested horizontal reversals / decision pairs | Requested vertical reversals / decision pairs | Positive-reward decisions / 1000 | Life losses |","|---|---:|---:|---:|---:|"]
        for name in stats["conditions"]:
            selected=[r for r in data if r["condition"]==name];counts=Counter()
            for r in selected:counts.update(r["counts"])
            denom=counts["decisions"]-len(selected)
            lines.append(f"| {name} | {100*counts.get('requested_x_reversals',0)/denom:.1f}% | {100*counts.get('requested_y_reversals',0)/denom:.1f}% | {1000*counts.get('positive_reward_decisions',0)/counts['decisions']:.1f} | {counts['life_losses']} |")
        if not calibration:
            lines += ["","| Pair | K | Samples | Greedy disagreement | Opposed horizontal | Opposed vertical |","|---|---:|---:|---:|---:|---:|"]
            for a,b in itertools.combinations(c["agents"],2):
                for k in c["intervals"]:
                    name=f"periodic-{a}-{b}-K{k}";counts=Counter()
                    for r in data:
                        if r["condition"]==name:counts.update(r["greedy"])
                    prefix=f"{a}-{b}:";n=counts[prefix+"samples"]
                    values=" | ".join(f"{100*counts[prefix+key]/n:.1f}%" for key in ("disagreement","opposed_horizontal","opposed_vertical"))
                    lines.append(f"| {a}–{b} | {k} | {n} | {values} |")
        lines += ["","Observation samples and life events are temporally dependent. Differences can reflect different state visitation and do not establish incompatible strategies, memorization or states absent from training. K1 handoff windows overlap; their raw counts are not independent trials. No game-specific position, pellet, ghost or death-cause detector was assumed in this pilot.",""]
    audit_path=args.bundle/"trace-audit.json"
    if audit_path.exists():
        audit=json.loads(audit_path.read_text())
        lines += [f"## Verification and runtime","",
            f"The independent audit passed {audit['episodes']} episodes and {audit['decisions']:,} decisions, including {audit['shared_observations']:,} shared-input samples. All {audit['identical_copy_comparisons']} identical-copy comparisons and {audit['snapshot_replays']} untouched-versus-restored fixed-action replays passed. Checks cover hashes, controllers, boundaries, rewards, clocks, observations, lives, termination and post-handoff windows.",""]
    episode_rows=[json.loads(l) for l in (args.bundle/"episodes.jsonl").read_text().splitlines()]
    total=sum(r["decisions"] for r in episode_rows)
    lines += [f"The stage records {meta['elapsed_seconds']/60:.2f} minutes of monotonic elapsed runtime, including controls and setup, with two isolated workers. Collected full-episode decisions divided by that time gives {total/meta['elapsed_seconds']:.1f} decisions/second including overhead; this is not a dedicated single-worker benchmark.","",
        "## Methods and limits","",
        f"Environment seeds begin at {c['episode_seed_start']}; exploration and schedule seeds add1000000 and2000000 respectively. Epsilon is .001, action repetition four, sticky probability .25, reward unclipped and frame limit108000. No forced serving, new training or life-loss reset. Network weights, ROM identity, action mapping, upstream revision and dependency versions are in run.json. Every decision boundary preserves the environment, stack and clock.","",
        "This third-game test can inform generality, not establish the proposed Seaquest mechanism. Do not pool native scores across games. Three training seeds provide limited population evidence, and passing the readiness screen does not establish comparable or equivalent skill.","",
        "[Protocol](mspacman-pilot-protocol.md) · [Checkpoint manifest](../configs/mspacman-checkpoints.json) · [Statistics](../"+str(args.bundle/"statistics.json")+") · [Audit](../"+str(args.bundle/"trace-audit.json")+")","",
        "```sh","python -m switching.mspacman_pilot analyze \\","  --source "+str(args.bundle)+" \\","  --output results/mspacman-"+("calibration" if calibration else "pilot")+"-reproduced","```","",
        "Portable reproduction recomputes numerical results but does not rerun the emulator. See [complete collection and audit instructions](mspacman-reproduction.md). Raw traces, ROMs and checkpoint weights remain local outside Git. Pretrained agents: supplied [`gogianu2022agents` entry](citation.bib).",""]
    text="\n".join(lines)
    for before,after in (("pointwise95%","pointwise 95%"),("Pointwise95%","Pointwise 95%"),
                         ("every37","every 37"),("at least20","at least 20"),
                         ("decision250","decision 250"),("add1000000 and2000000","add 1,000,000 and 2,000,000"),
                         ("limit108000","limit 108,000")):
        text=text.replace(before,after)
    report.write_text(text)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if calibration:
        fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
        for i,a in enumerate(c["agents"]):
            r=stats["conditions"]["solo-"+a]
            ax.vlines(i,r["ci_low"],r["ci_high"],color="#24738a");ax.plot(i,r["mean"],"o",color="#24738a")
        ax.set_xticks(range(len(c["agents"])),c["agents"]);ax.set_ylabel("Mean unclipped episode return")
        ax.set_title("MsPacman: 25 calibration episodes per policy\nPointwise 95% bootstrap intervals");ax.grid(axis="y",alpha=.2)
        for ext in ("png","pdf"):fig.savefig(args.bundle/("solo-baselines."+ext),dpi=180)
        plt.close(fig)
    else:
        pairs=list(itertools.combinations(c["agents"],2))
        fig,axes=plt.subplots(1,len(pairs),figsize=(4.4*len(pairs),4.2),sharey=True,squeeze=False,constrained_layout=True)
        for ax,(a,b) in zip(axes[0],pairs):
            values=[stats["conditions"][f"periodic-{a}-{b}-K{k}"] for k in (1,100)]
            ax.plot([1,100],[r["mean"] for r in values],"o-",color="#24738a",label="Switching")
            for k,r in zip((1,100),values):ax.vlines(k,r["ci_low"],r["ci_high"],color="#24738a")
            for agent,color in ((a,"#b35806"),(b,"#76529b")):
                r=stats["conditions"]["solo-"+agent];ax.axhline(r["mean"],linestyle="--",color=color,label=agent+" solo")
            ax.set_xscale("log");ax.set_xticks([1,100],["1","100"]);ax.set_xlabel("Decisions per control block, K")
            ax.set_title(a+" / "+b);ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
        axes[0,0].set_ylabel("Mean unclipped episode return")
        fig.suptitle("MsPacman focused pilot: 20 blocks; pointwise 95% return intervals")
        for ext in ("png","pdf"):fig.savefig(args.bundle/("switching-frequency."+ext),dpi=180)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,3.7),constrained_layout=True)
        for i,item in enumerate(stats["direct_comparisons"]):
            r=item["k1_minus_k100"];ax.hlines(i,r["ci_low"],r["ci_high"],color="#24738a");ax.plot(r["mean"],i,"o",color="#24738a")
        ax.set_yticks(range(len(pairs)),[" / ".join(pair) for pair in pairs]);ax.axvline(0,color="black",linewidth=.8)
        ax.set_xlabel("K1 − K100 return; positive favors fast switching");ax.set_title("Prospective pilot: pair-family adjusted bootstrap intervals")
        ax.grid(axis="x",alpha=.2)
        for ext in ("png","pdf"):fig.savefig(args.bundle/("direct-frequency-effects."+ext),dpi=180)
        plt.close(fig)
    print(json.dumps(dict(report=str(report))),flush=True)


if __name__=="__main__":main()
