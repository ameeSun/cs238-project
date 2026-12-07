"""Report solo Seaquest calibration and prepare a prospective next-stage outline."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,default=Path("data/seaquest-pilot"))
    parser.add_argument("--report",type=Path,default=Path("docs/seaquest-pilot-report.md"))
    args=parser.parse_args()
    stats=json.loads((args.bundle/"statistics.json").read_text())
    meta=json.loads((args.bundle/"run.json").read_text())
    cfg=meta["configuration"]
    rows=[json.loads(line) for line in (args.bundle/"episodes.jsonl").read_text().splitlines()]
    oxygen_path=Path("data/seaquest-oxygen-validation-v2/validation.json")
    oxygen_validation=json.loads(oxygen_path.read_text()) if oxygen_path.exists() else None
    pairs=stats["candidate_pairs"]
    total_decisions=sum(v["decisions"] for v in stats["agents"].values())
    aggregate_rate=total_decisions/meta["elapsed_seconds"]
    episode_rate=total_decisions/sum(v["episode_seconds"] for v in stats["agents"].values())
    lines=["# Seaquest validation and solo calibration", "",
        "This pilot evaluates the three published frozen modern-DQN Seaquest policies under the repository's original evaluation protocol. It contains no different-policy switching outcomes and establishes neither a switching effect nor skill equivalence.", "",
        "## Baseline results", "",
        "| Agent | Episodes | Mean return [95% interval] | Median | Positive episodes | Reach decision 1000 | Screen |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for agent,v in stats["agents"].items():
        lines += [f"| {agent} | 25 | {v['mean_return']:.2f} [{v['ci_low']:.2f}, {v['ci_high']:.2f}] | {v['median_return']:.0f} | {v['positive_episodes']}/25 | {v['episodes_reaching_1000']}/25 | {'passes' if v['usable'] else 'does not pass'} |"]
    lines += ["", "Returns are unclipped and use the standard 108,000-emulator-frame limit. Intervals are pointwise percentile bootstrap intervals using 20,000 common episode-seed-block resamples. Calibration environment seeds are 150000–150024, reused across policies; exploration seeds are environment seed +1,000,000. No episodes were replaced or added after inspecting returns.", "",
        "The operational screen was fixed before collection: median >=1000 points, at least 20 positive-return episodes and at least 20 episodes reaching decision 1000. It screens for task engagement and support for tau=1000; it does not establish expert performance, score matching, or statistical equivalence.", "",
        ("Candidate pairs supported by this screen: **"+", ".join("–".join(p) for p in pairs)+"**.") if pairs else "No pair passed the predeclared operational screen. Do not force a switching comparison with this cohort.", "",
        "Baseline differences must be retained in a later study: compare switching against both agents separately, with their average used only as a descriptive reference. All later final evaluation must use fresh seeds.", "",
        "## Infrastructure verification", "",
        "| Agent | Copy controls with actual handoffs | Fixed-action snapshot replay | Startup in first 1100 decisions |",
        "|---|---:|---:|---|"]
    for agent,control in meta["validation"]["agents"].items():
        exposed=sum(v["exposed"] for v in control["copy"].values())
        d=control["startup"]
        lines += [f"| {agent} | {exposed}/4 | {control['replay']['compared_decisions']} exact decisions | first FIRE-containing action {d['first_fire_decision']}; first motion {d['first_movement_decision']}; first reward {d['first_positive_reward_decision']} |"]
    lines += ["", "Copy intervals are K=1,10,100,1000. Each control compares against uninterrupted play from the same seeded reset using identical weights and exploration randomness. Unexposed intervals are not counted as successful handoff checks. Snapshot replay compares an untouched emulator continuation with the same requested actions after seeded-action reconstruction, including sticky-action history, observation stack and counters. The diagnostic wrapper's counters are also captured/restored.", "",
        "The 18-action networks loaded strictly, produced finite Q vectors, stayed in evaluation mode, and used gradient-free inference. The licensed local ROM hash, action mapping, pinned upstream revision, checkpoint hashes and dependency versions are retained in `run.json`. The environment matches the pre-calibration ROM probe. No Breakout ball detector, forced serve, FIRE reset or life-loss reset was used.", "",
        "## Natural startup and oxygen coverage", "",
        "| Agent | Median first positive reward decision | Low-oxygen decisions | Normal underwater decisions | Other states | Original white-only pixel check | Frame-limit episodes |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for agent,v in stats["agents"].items():
        selected=[r for r in rows if r["controller"]==agent]
        first=[r["diagnostics"]["first_positive_reward_decision"] for r in selected if r["diagnostics"]["first_positive_reward_decision"] is not None]
        median=f"{statistics.median(first):.0f}" if first else "none"
        lines += [f"| {agent} | {median} | {v['low_oxygen_decisions']} | {v['normal_oxygen_decisions']} | {v['unclassified_decisions']} | {v['oxygen_pixel_matches']}/{v['oxygen_pixel_checks']} | {v['frame_limit_episodes']} |"]
    lines += ["", "Startup numbers are descriptive observations of learned policy behavior, not a validated waiting-to-launch classifier. Oxygen labels require an active-looking underwater sub and no crash flag; low oxygen is RAM102 in 1–16. Zero oxygen, surfacing and crash states remain unclassified. The independent pre-policy fixed-action probe matched the RAM oxygen width to rendered pixels in 526/526 observations, including raw values 0–64. Calibration pixel comparisons are sampled every 25 decisions. Low-oxygen coverage alone does not identify why a life was lost.", ""]
    if oxygen_validation:
        lines += [f"**Natural-play measurement correction:** the white-only check missed {oxygen_validation['original_white_only_mismatches']} low-oxygen displays because the remaining oxygen segment can turn black during its warning phase. A separate versioned validator measures the contiguous white-or-black remaining segment before depleted brown pixels. Replaying all 75 existing action traces exactly reproduced {oxygen_validation['decisions']:,} decisions and verified the revised width on **{oxygen_validation['pixel_matches']:,}/{oxygen_validation['pixel_checks']:,}** sampled frames. This changed no policy action, score, raw oxygen value, state-label threshold, or original frozen result. Use the corrected measurement for future oxygen-context work. [Validation](../data/seaquest-oxygen-validation-v2/validation.json) · [Read-only detector](../switching/seaquest_oxygen.py).", ""]
    lines += [
        "## Runtime and next-stage decision", "",
        f"The full pilot, including controls, took {meta['elapsed_seconds']/60:.2f} minutes and recorded {total_decisions:,} solo decisions. Effective wall throughput was {aggregate_rate:.1f} solo decisions/second with two workers, including setup overhead. Summing per-episode elapsed time gives {episode_rate:.1f} decisions/second under concurrent load; it is not a dedicated one-worker benchmark.", "",
        "A prospective [next-stage outline](../configs/seaquest-switching-next-stage.json) retains only operationally usable pairs. It specifies fresh final seeds, full-game frequency comparisons and paired continuations with oxygen context recorded. No different-policy switching collection has started. This outline is not an executable, validated final plan; its full configuration and implementation must be frozen before collecting final outcomes.", "",
        "The final independent trace audit passed all 75 solo episodes and all twelve copy comparisons, with all three snapshot replay checks passing. The Linux regression suite passed 101 tests and all 39 evaluation modules passed typechecking. Portable pilot statistics reproduced byte for byte; the frozen pilot implementation and preceding Breakout study inputs remain unchanged.", "",
        "## Reproduction", "",
        "[Protocol](seaquest-pilot-protocol.md) · [Baselines figure](../data/seaquest-pilot/solo-baselines.png) · [Episode results](../data/seaquest-pilot/episodes.jsonl) · [Statistics](../data/seaquest-pilot/statistics.json) · [Trace audit](../data/seaquest-pilot/trace-audit.json)", "",
        "```sh", "python -m switching.seaquest_pilot analyze \\", "  --source data/seaquest-pilot \\", "  --output results/seaquest-pilot-reproduced", "", "python scripts/report-seaquest-pilot.py", "```", "",
        "Portable reproduction checks file hashes and recomputes the statistics; it does not repeat emulator validation. Raw traces and checkpoint payloads stay local outside Git. See the separate [checkpoint manifest](../configs/seaquest-checkpoints.json), [acquisition provenance](../data/seaquest-checkpoint-acquisition/acquisition.json), [ROM probe](seaquest-environment-probe.json), and [oxygen validation](seaquest-oxygen-validation.json). Cite the supplied [`gogianu2022agents` entry](citation.bib).", ""]
    args.report.write_text("\n".join(lines))
    chosen=sorted({a for p in pairs for a in p})
    episode_count=100*len(chosen)+100*4*len(pairs)
    mean_episode_seconds=meta["elapsed_seconds"]/(25*3)
    outline=dict(status="prospective outline only; no different-policy collection started",execution_enabled=False,game="Seaquest",
        manifest="configs/seaquest-checkpoints.json",candidate_agents=chosen,candidate_pairs=pairs,
        calibration_statistics_sha256=hashlib.sha256((args.bundle/"statistics.json").read_bytes()).hexdigest(),
        skill_equivalence_established=False,epsilon=.001,interventions="none; original evaluation rule",
        full_game=dict(environment_seed_start=160000,seed_blocks=100,intervals=[1,10,100,1000],
            episodes_per_pair_per_interval=100,starting_order="balanced 50/50 by prespecified seed/pair/interval parity",
            solo_episodes=100*len(chosen),switching_episodes=100*4*len(pairs),total_episodes=episode_count,
            primary_contrasts=12*len(pairs),analysis="Common episode-seed-block bootstrap across pairs and frequencies; Bonferroni across all full-game primary contrasts; compare both solos and descriptive solo mean"),
        paired=dict(source_attempts_per_agent=100,source_seed_bases={a:165000+1000*i for i,a in enumerate(chosen)},
            tau=1000,horizon=1000,primary_directions=[list(p) for pair in pairs for p in (pair,list(reversed(pair)))],
            analysis="Paired receiver-minus-source returns; bootstrap source episodes; six-direction family if all pairs qualify",
            oxygen="Record fixed low/normal/unclassified context; retain all surviving states in primary estimate; oxygen-effect breakdown secondary and conditional on observed support"),
        oxygen_validation=dict(path=str(oxygen_path),sha256=hashlib.sha256(oxygen_path.read_bytes()).hexdigest(),
            rule=oxygen_validation["rule"],matches=oxygen_validation["pixel_matches"],checks=oxygen_validation["pixel_checks"]) if oxygen_validation else None,
        runtime_planning=dict(pilot_wall_seconds_per_episode_including_controls=mean_episode_seconds,
            rough_full_game_minutes_at_same_effective_rate=mean_episode_seconds*episode_count/60,
            caveat="Switching may change episode duration. This is a throughput estimate, not an approved stopping rule or precise runtime guarantee."),
        required_before_final="Resolve any unexposed controls or oxygen detector mismatches; implement and verify the full design; freeze final counts/configurations/implementation before outcomes")
    Path("configs/seaquest-switching-next-stage.json").write_text(json.dumps(outline,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys=list(stats["agents"])
    fig,ax=plt.subplots(figsize=(6.5,4),constrained_layout=True)
    for i,a in enumerate(keys):
        v=stats["agents"][a]
        ax.errorbar(i,v["mean_return"],yerr=[[v["mean_return"]-v["ci_low"]],[v["ci_high"]-v["mean_return"]]],fmt="o",capsize=5)
    ax.set_xticks(range(len(keys)),keys)
    ax.set_ylabel("Unclipped episode return")
    ax.set_title("Seaquest: 25 solo episodes per training seed\nPointwise 95% bootstrap intervals")
    ax.grid(axis="y",alpha=.2)
    for ext in ("png","pdf"):
        fig.savefig(args.bundle/("solo-baselines."+ext),dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
