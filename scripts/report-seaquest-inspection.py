"""Present exploratory return accounting, behavior and exact-replay diagnostics."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import numpy as np

VERTICAL=[0,0,-1,0,0,1,-1,-1,1,1,-1,0,0,1,-1,-1,1,1]

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def pooled(group, key):
    total=Counter()
    for r in group:
        total.update(r[key])
    return total


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("data/seaquest-frequency-inspection"))
    parser.add_argument("--replay",type=Path,default=Path("results/seaquest-frequency-replay"))
    parser.add_argument("--report",type=Path,default=Path("docs/seaquest-frequency-inspection.md"))
    args=parser.parse_args()
    stats=json.loads((args.source/"statistics.json").read_text())
    basic=rows(args.source/"episodes.jsonl")
    provenance=json.loads((args.source/"provenance.json").read_text())
    validation=json.loads((args.replay/"run.json").read_text())
    if validation["status"]!="complete" or validation["pilot"] or validation["episodes"]!=900:
        raise ValueError("Require the completed 900-episode final replay")
    if sha(args.replay/"episodes.jsonl")!=validation["episodes_sha256"]:
        raise ValueError("Replay outcomes changed")
    if any(validation[k]!=provenance[k] for k in ("settings_sha256","source_run_sha256")):
        raise ValueError("Replay and trace summaries have different inputs")
    replay=rows(args.replay/"episodes.jsonl")
    if {r["episode_id"] for r in replay}!={r["episode_id"] for r in basic}:
        raise ValueError("Replay covers a different cohort")
    for r in replay:
        if sha(args.replay/r["telemetry"])!=r["telemetry_sha256"]:
            raise ValueError("Sampled action telemetry changed")
    cargo_contexts={label:Counter() for label in ("six_underwater","zero_to_three_underwater")}
    for r in replay:
        if r["condition"]!="solo-seed0":
            continue
        with np.load(args.replay/r["telemetry"]) as data:
            x=data["rows"]
            active=(x[:,6]==0)&(x[:,3]>46)&(x[:,3]<=141)
            for label,mask in (("six_underwater",active&(x[:,5]==6)),
                               ("zero_to_three_underwater",active&(x[:,5]<=3))):
                selected=x[mask]
                c=cargo_contexts[label]
                c["samples"]+=len(selected)
                c["episodes"]+=bool(len(selected))
                if not len(selected):
                    continue
                actions=selected[:,9:12]
                vertical=np.asarray(VERTICAL)[actions]
                for i in range(3):
                    c[f"seed{i}_up"]+=int((vertical[:,i]<0).sum())
                    c[f"seed{i}_down"]+=int((vertical[:,i]>0).sum())
                for i in (1,2):
                    c[f"seed0_up_seed{i}_down"]+=int(((vertical[:,0]<0)&(vertical[:,i]>0)).sum())
    agents=provenance["settings"]["agents"]
    pairs=list(itertools.combinations(agents,2))
    diagnostic={}
    for name,v in stats["conditions"].items():
        selected=[r for r in basic if r["condition"]==name]
        replayed=[r for r in replay if r["condition"]==name]
        counts=pooled(replayed,"counts")
        t=v["totals"]
        n=t["decisions"]
        motion=t["motion_samples"]
        pixel=pooled(replayed,"diver_pixels")
        values=dict(episodes=len(selected),episodes_reaching_six=sum("6" in r["diver_load"] for r in selected),
            recorded_life_losses=sum(e["loss"] for r in selected for e in r["life_events"]),
            mean_position_valid_decisions=t["position_proxy_decisions"]/len(selected),
            mean_raw_diver_increases=t.get("diver_increase_proxy",0)/len(selected),
            mean_six_decreases_near_surface=t.get("six_to_lower_near_surface_proxy",0)/len(selected),
            fire_request_fraction=t["fire_requests"]/n,requested_vertical_reversal_fraction=t["requested_y_reversals"]/n,
            requested_horizontal_reversal_fraction=t["requested_x_reversals"]/n,
            actual_vertical_reversal_fraction=t["actual_y_reversals"]/motion,
            actual_horizontal_reversal_fraction=t["actual_x_reversals"]/motion,
            mean_absolute_vertical_motion=t["absolute_y_motion"]/motion,
            mean_absolute_horizontal_motion=t["absolute_x_motion"]/motion,
            stationary_fraction=t["stationary_decisions"]/motion,
            sampled_observations=counts["sampled_observations"],
            actor_requested_not_greedy=counts["actor_requested_not_greedy"],
            oxygen_pixel_checks=counts["oxygen_pixel_checks"],oxygen_pixel_matches=counts["oxygen_pixel_matches"],
            diver_pixel_counts=dict(pixel),greedy={})
        for a,b in pairs:
            prefix=f"{a}-{b}:all:"
            samples=counts[prefix+"samples"]
            values["greedy"][f"{a}-{b}"]=dict(samples=samples,**{metric:counts[prefix+metric]/samples
                for metric in ("action_disagreement","opposed_vertical","opposed_horizontal","fire_disagreement")})
        diagnostic[name]=values
    result=dict(diagnostics=diagnostic,direct_comparisons=stats["direct_comparisons"],
        seed0_generated_cargo_contexts={k:dict(v) for k,v in cargo_contexts.items()},
        caution="Exploratory observational diagnostics. Sampled observations and life events are dependent. No mediation, death-cause or training-memorization claim.")
    (args.source/"diagnostics.json").write_text(json.dumps(result,indent=2)+"\n")
    for name in ("run.json","episodes.jsonl"):
        (args.source/("replay-validation.json" if name=="run.json" else "replay-episodes.jsonl")).write_bytes((args.replay/name).read_bytes())
    with ZipFile(args.source/"sampled-actions.zip","w",compression=ZIP_STORED) as archive:
        for r in replay:
            archive.write(args.replay/r["telemetry"],arcname=r["telemetry"])
    lines=["# Why switching frequency changes Seaquest performance", "",
        "This is an exploratory investigation of the completed frozen-policy study, using only its existing trajectories. It adds no training or new policy-performance episodes. It compares K=1 with K=100 for all three pairs, plus all three solo references: **900 episodes** over the same 100 environment-seed blocks. Original results and frozen plans are unchanged.", "",
        "## What the data explain", "",
        "The direction of the score difference is explained arithmetically by a trade-off between episode duration and scoring rate. **K=1 produces longer mean games for all pairs.** With seed 0 involved, the loss of scoring efficiency overwhelms that extra duration. For seeds 1–2, the extra duration outweighs the smaller efficiency loss. This accounting describes the observed means; it is not a causal mediation analysis.", "",
        "| Pair | K | Mean return | Mean decisions | Reward per 1,000 decisions |", "|---|---:|---:|---:|---:|"]
    for a,b in pairs:
        for k in (1,100):
            v=stats["conditions"][f"periodic-{a}-{b}-K{k}"]
            lines.append(f"| {a}–{b} | {k} | {v['mean_return']:.1f} | {v['mean_decisions']:.1f} | {v['reward_per_1000_decisions']:.1f} |")
    lines += ["", "Scoring rate here is total reward divided by total decisions, not an unweighted mean of per-episode ratios. Therefore mean return = mean duration × pooled scoring rate exactly. Longer time also changes which states are visited; this does not estimate what would happen if duration could be held fixed.", "",
        "Every episode in this diagnostic cohort has four recorded life losses. The original episode summaries record no frame-cap endings. Position-valid decision counts (RAM105 zero before/after, no life-loss transition) are also longer at K=1, so the duration pattern is not solely a difference in excluded death/transition frames. This check does not identify causes of life loss.", "",
        "## Direct K=100 versus K=1 comparison", "",
        "| Pair | K100 − K1 mean return [three-comparison adjusted interval] | Duration accounting component | Scoring-rate accounting component |", "|---|---:|---:|---:|"]
    for r in stats["direct_comparisons"]:
        lo,hi=r["family_ci"]
        lines.append(f"| {'–'.join(r['pair'])} | {r['mean_k100_minus_k1']:+.1f} [{lo:+.1f}, {hi:+.1f}] | {r['duration_component']:+.1f} | {r['rate_component']:+.1f} |")
    lines += ["", "These direct contrasts were chosen after inspecting the primary frequency curves, so they are **post hoc, exploratory**. They use 100,000 common seed-block bootstrap draws, seed 20261205, and Bonferroni adjustment across the three direct comparisons (alpha=.05/3 per interval). Environment seed, exploration seed and initial agent match between K=1 and K=100 in every block. This is a separate new analysis, not a revision of the original 36-contrast primary family. The seed1–seed2 upper endpoint is close to zero and should not be described as strong confirmation.", "",
        "The symmetric decomposition uses (D100−D1)×(r100+r1)/2 for duration and (r100−r1)×(D100+D1)/2 for rate; the two components sum to the observed return difference. Their units are points. They are accounting terms, not independently estimated causal contributions.", "",
        "## Evidence of different ways of playing", "",
        "| Solo policy | Mean return | Reward per 1,000 decisions | Positive-reward decisions per 1,000 | Mean positive reward | Episodes reaching six-diver load proxy |", "|---|---:|---:|---:|---:|---:|"]
    for a in agents:
        name="solo-"+a;v=stats["conditions"][name];d=diagnostic[name]
        lines.append(f"| {a} | {v['mean_return']:.1f} | {v['reward_per_1000_decisions']:.1f} | {v['positive_reward_events_per_1000']:.1f} | {v['mean_positive_reward']:.2f} | {d['episodes_reaching_six']}/100 |")
    lines += ["", "Seed 0 frequently accumulates six divers and receives larger rewards per positive-reward decision. Under the active-state measurement rule, seeds 1 and 2 never exceed a three-diver load in these solo traces and receive almost exclusively 20-point reward increments. This is consistent with a collection/return-oriented seed-0 strategy versus more sustained low-value scoring by seeds 1 and 2. It is not an exact classification of every reward as an enemy kill or diver bonus.", "",
        "The [original Activision manual](https://atariage.com/manual_html_page.php?SoftwareLabelID=424) explains why diver load matters: a full six-diver return yields rewards and changes subsequent enemy scoring, while partial surfacing removes a diver and refills oxygen. Surfacing/progression can also change difficulty, so duration differences need not reflect survival skill on equally difficult states. The manual alone does not identify which mechanism caused a particular trace event. [Primary-source mechanics and RAM limitations](seaquest-mechanics-research.md).", "",
        "| Pair | K | Positive-reward decisions per 1,000 | Mean positive reward | Episodes reaching six-diver load proxy | Mean raw diver-count increases |", "|---|---:|---:|---:|---:|---:|"]
    for a,b in pairs:
        for k in (1,100):
            name=f"periodic-{a}-{b}-K{k}";v=stats["conditions"][name];d=diagnostic[name]
            lines.append(f"| {a}–{b} | {k} | {v['positive_reward_events_per_1000']:.1f} | {v['mean_positive_reward']:.2f} | {d['episodes_reaching_six']}/100 | {d['mean_raw_diver_increases']:.2f} |")
    lines += ["", "With seed 0 involved, K=1 reduces the frequency of reward-producing decisions. In pair 0–2, it also reduces the size of positive rewards and the frequency of reaching six divers. Thus the observed loss is not explained by the faster schedule ending games sooner. Longer blocks appear to preserve more productive behavior, although even K=100 remains below both solo returns in the original adjusted analysis.", "",
        "## Shared-observation action conflict", "",
        "Each sampled input is the exact shared four-frame stack from the original trajectory, presented to all three frozen policies in evaluation mode. Greedy inference changes no saved action. The same replay then executes the originally requested action and checks the next observation hash, reward, lives, clock, RAM and termination. A stride of 37 decisions covers different offsets within 100-decision blocks; the validation pilot used stride 17.", "",
        "| Pair | K | Greedy action disagreement | Opposite vertical requests | Opposite horizontal requests | Fire disagreement | Sampled observations |", "|---|---:|---:|---:|---:|---:|---:|"]
    for a,b in pairs:
        for k in (1,100):
            g=diagnostic[f"periodic-{a}-{b}-K{k}"]["greedy"][f"{a}-{b}"]
            cells=" | ".join(f"{100*g[key]:.1f}%" for key in ("action_disagreement","opposed_vertical","opposed_horizontal","fire_disagreement"))
            lines.append(f"| {a}–{b} | {k} | {cells} | {g['samples']:,} |")
    lines += ["", "Opposite vertical requests mean one policy chooses an UP-containing action and the other a DOWN-containing action on the same observation. [ALE action definitions](https://ale.farama.org/environments/seaquest/#actions). All action-conflict rates are pooled over sampled decisions and descriptive. Observations are temporally dependent and are not independent statistical replicates. The compared schedules also visit different states; a difference in disagreement rates across schedules is not itself a controlled intervention on disagreement.", "",
        "| Pair | K | Consecutive requested vertical reversals | Consecutive requested horizontal reversals | Actual vertical motion reversals |", "|---|---:|---:|---:|---:|"]
    for a,b in pairs:
        for k in (1,100):
            d=diagnostic[f"periodic-{a}-{b}-K{k}"]
            lines.append(f"| {a}–{b} | {k} | {100*d['requested_vertical_reversal_fraction']:.1f}% | {100*d['requested_horizontal_reversal_fraction']:.1f}% | {100*d['actual_vertical_reversal_fraction']:.1f}% |")
    lines += ["", "Requested reversals require opposite nonzero directions on consecutive decisions; an intervening neutral request breaks the sequence. Actual motion reversals use logged player-position changes, excluding life-loss transitions, nonzero RAM105 states and jumps larger than 16 pixels. Position and crash-byte semantics remain proxies. Sticky actions mean requested movement need not occur immediately. Reversals are not intrinsically failures: seed 0 also reverses vertically frequently in productive solo play. Horizontal reversals alone cannot explain the pattern: pair 1–2 also reverses frequently at K=1 without the same scoring collapse.", "",
        "A more specific action check uses only seed-0-generated solo observations, so every policy receives the identical inputs within each subset:", "",
        "| Carried-diver context | Source episodes represented | Sampled inputs | Policy | UP-containing greedy action | DOWN-containing greedy action |", "|---|---:|---:|---|---:|---:|"]
    for label,c in cargo_contexts.items():
        for a in agents:
            up=100*c[a+"_up"]/c["samples"] if c["samples"] else float("nan")
            down=100*c[a+"_down"]/c["samples"] if c["samples"] else float("nan")
            lines.append(f"| {label} | {c['episodes']} | {c['samples']} | {a} | {up:.1f}% | {down:.1f}% |")
    lines += ["", "These subsets require 46<y<=141 and RAM105 zero. The six-diver and lower-load subsets differ in position, oxygen and progress; their differences are not a controlled intervention on diver load. Counts and joint seed0-UP/receiver-DOWN votes are retained in the numerical diagnostics. Repeated frames from the same source episode are not independent replications.", ""]
    if (args.source/"shared-state-example.json").exists():
        ex=json.loads((args.source/"shared-state-example.json").read_text())
        actions=", ".join(f"{a}: action {v}" for a,v in ex["greedy_actions"].items())
        lines += [f"An [explicitly selected shared-state illustration](../data/seaquest-frequency-inspection/shared-state-conflict.png) shows source episode {ex['seed']}, decision {ex['decision']}, with six visible HUD icons. Greedy outputs are {actions}. It shows that the policies can issue conflicting vertical requests from the same input; it does not establish how often that occurs or what either continuation would score. [Selection and exact-replay record](../data/seaquest-frequency-inspection/shared-state-example.json).", ""]
    lines += [
        "The strongest supported interpretation is that rapid alternation with seed 0 combines policies that often disagree about vertical movement and exhibit different collection/scoring behavior. Longer blocks reduce reversals and recover scoring efficiency. Seeds 1 and 2 show more similar scoring behavior and less vertical opposition; rapid alternation retains a longer game, which offsets its modestly lower scoring rate. **These associations support a strategy-interference hypothesis, not a proven causal mechanism.** In particular, this replay does not establish why pair 1–2 gains duration at K=1. Firing differences, enemy geometry, progress and the states reached by each composite policy remain alternative or interacting explanations.", "",
        "## Verification and limits", ""]
    pixels=validation["diver_pixels"]
    checks=sum(r["counts"]["oxygen_pixel_checks"] for r in replay)
    matches=sum(r["counts"]["oxygen_pixel_matches"] for r in replay)
    lines += [f"The final replay exactly reproduces **{validation['verified_decisions']:,} decisions across 900 episodes**. Oxygen pixels match {matches:,}/{checks:,} sampled frames. The collected-diver HUD has {pixels.get('match',0):,} exact six-slot occupancy matches, {pixels.get('six_blink_ambiguous',0):,} ambiguous all-off six-diver blink frames, {pixels.get('mismatch',0):,} mismatches and {pixels.get('invalid',0):,} out-of-range counters. Blinking frames are not counted as validated visible six-diver displays. The complete per-value counts and sampled actions are retained in the replay artifacts.", "",
        "HUD occupancy supports the raw carried-diver counter, not an exact delivery detector. Raw-count increases/decreases near the surface are explicitly proxies; collision, partial surfacing and conversion animation can affect them. We do not assign causes of life loss from oxygen or RAM105, and do not infer that states were absent from training. None of these agents were established as equally skilled. Only three training runs are represented; pairs share agents and seed blocks.", "",
        "A causal test would need fresh matched states and a controlled change that reduces vertical conflict or preserves a collection sequence while retaining the handoff rate. The current investigation identifies that as a testable explanation; it does not replace such an intervention.", "",
    ]
    if (args.source/"verification.json").exists():
        verified=json.loads((args.source/"verification.json").read_text())
        lines += [f"The full Linux suite passed {verified['linux_tests']} tests, including five new diagnostic tests. Portable return statistics, sampled greedy-action counts and cargo-context counts reproduced exactly, and the frozen primary inputs remain unchanged. [Verification](../data/seaquest-frequency-inspection/verification.json).", ""]
    lines += [
        "## Reproduction and artifacts", "",
        "[Exploratory settings](../configs/seaquest-frequency-inspection.json) · [Trace summaries](../data/seaquest-frequency-inspection/statistics.json) · [Behavior/action diagnostics](../data/seaquest-frequency-inspection/diagnostics.json) · [Replay validation](../data/seaquest-frequency-inspection/replay-validation.json) · [Return accounting figure](../data/seaquest-frequency-inspection/return-accounting.png) · [Action-conflict figure](../data/seaquest-frequency-inspection/action-conflicts.png)", "",
        "```sh", "# Portable numerical check: no ROM, checkpoints or Torch needed.", "python scripts/reproduce-seaquest-inspection.py", "", "# Full reconstruction from existing raw traces:", "python scripts/inspect-seaquest-frequency.py", "# In the original-dependency Linux image, with local ROM/checkpoints:", "python scripts/replay-seaquest-frequency.py", "python scripts/seaquest-inspection-example.py", "python scripts/report-seaquest-inspection.py", "```", "",
        "Full reconstruction requires ignored raw traces, the licensed ROM, the selected checkpoints, and a new replay output directory. The compact bundle includes episode-level summaries and sampled numeric NPZ action telemetry in a ZIP; it includes no weights, ROM or processed frame stacks. Portable verification recomputes the numerical statistics and action-conflict/cargo counts but cannot repeat emulator or pixel validation. Frozen primary results remain in the [original Seaquest report](seaquest-switching-report.md). Cite the pretrained repository using the supplied [`gogianu2022agents` entry](citation.bib).", ""]
    args.report.write_text("\n".join(lines))
    figures(args.source,stats,diagnostic,pairs)
    names=["episodes.jsonl","statistics.json","provenance.json","diagnostics.json","replay-validation.json","replay-episodes.jsonl","sampled-actions.zip"]
    names += [name for name in ("shared-state-frame.png","shared-state-example.json") if (args.source/name).exists()]
    (args.source/"bundle.json").write_text(json.dumps(dict(files_sha256={name:sha(args.source/name) for name in names},
        analysis="Exploratory frozen-trajectory follow-up; does not replace primary study"),indent=2)+"\n")
    print(json.dumps(dict(report=str(args.report),verified_episodes=len(replay),sampled_observations=checks)),flush=True)


def figures(output, stats, diagnostic, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    colors=("#24738a","#c26932")
    fig,axes=plt.subplots(3,3,figsize=(11,8),sharey="row",constrained_layout=True)
    for j,(a,b) in enumerate(pairs):
        for i,(key,label) in enumerate((("mean_return","Episode return"),("mean_decisions","Episode decisions"),("reward_per_1000_decisions","Reward / 1,000 decisions"))):
            values=[stats["conditions"][f"periodic-{a}-{b}-K{k}"][key] for k in (1,100)]
            ax=axes[i,j]
            ax.bar([0,1],values,color=colors,width=.6)
            ax.set_xticks([0,1],["K=1","K=100"])
            ax.set_ylim(0,max(v[key] for n,v in stats["conditions"].items() if n.startswith("periodic"))*1.15)
            ax.bar_label(ax.containers[0],labels=[f"{v:.0f}" for v in values],padding=3,fontsize=9)
            ax.grid(axis="y",alpha=.2)
            if j==0:ax.set_ylabel(label)
            if i==0:ax.set_title(f"{a} / {b}")
    fig.suptitle("Longer K=1 games: scoring-efficiency loss dominates with seed 0\nDescriptive means; accounting is not causal mediation")
    for ext in ("png","pdf"):fig.savefig(output/("return-accounting."+ext),dpi=180)
    plt.close(fig)
    if (output/"shared-state-example.json").exists():
        ex=json.loads((output/"shared-state-example.json").read_text())
        action_names=["NOOP","FIRE","UP","RIGHT","LEFT","DOWN","UPRIGHT","UPLEFT","DOWNRIGHT","DOWNLEFT",
                      "UPFIRE","RIGHTFIRE","LEFTFIRE","DOWNFIRE","UPRIGHTFIRE","UPLEFTFIRE","DOWNRIGHTFIRE","DOWNLEFTFIRE"]
        fig,axes=plt.subplots(1,2,figsize=(8,5.8),gridspec_kw=dict(width_ratios=[1,1.2]),constrained_layout=True)
        axes[0].imshow(plt.imread(output/"shared-state-frame.png"),interpolation="nearest")
        from matplotlib.patches import Rectangle
        axes[0].add_patch(Rectangle((58,178),48,9,fill=False,edgecolor="#ffdd44",linewidth=1.3))
        axes[0].axis("off")
        axes[1].axis("off")
        for i,(agent,action) in enumerate(ex["greedy_actions"].items()):
            direction="UP" if VERTICAL[action]<0 else "DOWN" if VERTICAL[action]>0 else "NO VERTICAL INPUT"
            axes[1].text(.02,.85-.25*i,f"{agent}: {direction}\n{action_names[action]}",fontsize=16,
                         color="#24738a" if VERTICAL[action]<0 else "#c26932",transform=axes[1].transAxes)
        axes[1].text(.02,.03,"All receive the same four-frame stack.\nLatest RGB frame shown at left.\nSix HUD icons verified against RAM62.",fontsize=10,transform=axes[1].transAxes)
        fig.suptitle(f"One selected state, conflicting greedy actions\nEpisode {ex['seed']}, decision {ex['decision']}; illustrative, not a causal test")
        for ext in ("png","pdf"):fig.savefig(output/("shared-state-conflict."+ext),dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),sharey=True,constrained_layout=True)
    for ax,(key,title) in zip(axes,(("action_disagreement","Any greedy-action disagreement"),("opposed_vertical","Opposite vertical requests"),("opposed_horizontal","Opposite horizontal requests"))):
        for offset,k,color in ((-.18,1,colors[0]),(.18,100,colors[1])):
            values=[100*diagnostic[f"periodic-{a}-{b}-K{k}"]["greedy"][f"{a}-{b}"][key] for a,b in pairs]
            bars=ax.bar(np.arange(3)+offset,values,width=.34,color=color,label=f"K={k}")
            ax.bar_label(bars,labels=[f"{v:.1f}" for v in values],padding=3,fontsize=8)
        ax.set_xticks(range(3),["0–1","0–2","1–2"])
        ax.set_xlabel("Training-seed pair")
        ax.set_title(title)
        ax.set_ylim(0,105)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("% of sampled shared observations")
    axes[0].legend()
    fig.suptitle("Shared-input action conflict: exploratory, decision-weighted diagnostics")
    for ext in ("png","pdf"):fig.savefig(output/("action-conflicts."+ext),dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
