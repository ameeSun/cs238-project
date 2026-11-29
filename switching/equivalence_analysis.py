"""Paired, source-balanced continuation equivalence with a fixed raw-score margin."""

import math
import random
import statistics
from typing import Any, Dict, List, Sequence

from .analysis import percentile


def equivalence_verdict(low: float, high: float, margin: float) -> str:
    if not all(math.isfinite(v) for v in (low, high, margin)) or low > high or margin <= 0:
        raise ValueError("Invalid interval or margin")
    if low > -margin and high < margin:
        return "equivalent_within_margin"
    if low > margin or high < -margin:
        return "difference_beyond_margin"
    return "inconclusive"


def planned_count(pairs: Sequence[Dict[str, Any]], attempted: int) -> Dict[str, Any]:
    groups = [[r["delta"] for r in pairs if r["source"] == source] for source in ("seed0", "seed2")]
    if any(len(g) < 2 for g in groups) or attempted < len(pairs):
        raise ValueError("Pilot requires at least two paired episodes per source")
    sd = math.sqrt(sum(statistics.variance(g) for g in groups) / 2)
    # Normal approximation: 80% probability the two-sided 95% CI fits ±10 when true difference is zero.
    target = math.ceil(((1.959963984540054 + 1.281551565544601) * sd / 10) ** 2)
    eligibility = len(pairs) / attempted
    attempts = min(600, max(200, math.ceil(target / eligibility / 20) * 20))
    return dict(pilot_states=len(pairs), pilot_attempts=attempted, eligible_fraction=eligibility,
        paired_sd_by_source={s: statistics.stdev(g) for s, g in zip(("seed0", "seed2"), groups)},
        planning_sd=sd, target_eligible_states=target, final_attempts=attempts,
        capped=target / eligibility > 600,
        rule="N=ceil20(((1.959964+1.281552)*pilot_SD/10)^2 / eligibility), bounded to [200,600]; pilot means unused",
        caveat="Approximate 80% power at true difference zero; not a guarantee, especially if capped or the true difference is nonzero")


def equivalence_statistics(pairs: Sequence[Dict[str, Any]], margin: float = 10,
                           repetitions: int = 20000, seed: int = 2026) -> Dict[str, Any]:
    if repetitions < 100:
        raise ValueError("Need at least 100 bootstrap replicates")
    groups: List[List[Dict[str, Any]]] = [[r for r in pairs if r["source"] == s] for s in ("seed0", "seed2")]
    if any(len(g) < 2 for g in groups) or len({r["source_episode"] for r in pairs}) != len(pairs):
        raise ValueError("Require two sources and one paired snapshot per independent source episode")
    for r in pairs:
        if (r["source"] not in ("seed0", "seed2") or not math.isfinite(r["delta"])
                or r["delta"] != r["returns"]["seed0"] - r["returns"]["seed2"]):
            raise ValueError("Paired return identity or sign is invalid")
    if sum(map(len, groups)) != len(pairs):
        raise ValueError("Unknown source")
    rng = random.Random(seed)
    boot = []
    source_boot: List[List[float]] = [[], []]
    for _ in range(repetitions):
        draws = [statistics.mean(rng.choice(g)["delta"] for _ in g) for g in groups]
        boot.append(statistics.mean(draws))
        for values, draw in zip(source_boot, draws):
            values.append(draw)
    mean = statistics.mean(statistics.mean(r["delta"] for r in g) for g in groups)
    low, high = percentile(boot, .025), percentile(boot, .975)
    sources = []
    for source, group, draws in zip(("seed0", "seed2"), groups, source_boot):
        # Two secondary source contrasts, Bonferroni-adjusted 97.5% intervals.
        sl, sh = percentile(draws, .0125), percentile(draws, .9875)
        sources.append(dict(source=source, states=len(group), mean_delta=statistics.mean(r["delta"] for r in group),
            ci_low=sl, ci_high=sh, verdict=equivalence_verdict(sl, sh, margin),
            mean_returns={name: statistics.mean(r["returns"][name] for r in group) for name in ("seed0", "seed2")}))
    return dict(mean_delta=mean, ci_low=low, ci_high=high, confidence=.95, margin=margin,
        verdict=equivalence_verdict(low, high, margin), stricter_margin_5=equivalence_verdict(low, high, 5),
        descriptive_90_ci=[percentile(boot, .05), percentile(boot, .95)],
        mean_returns={name: statistics.mean(statistics.mean(r["returns"][name] for r in g) for g in groups)
                      for name in ("seed0", "seed2")},
        source_results=sources, source_weights={"seed0": .5, "seed2": .5}, states=len(pairs),
        bootstrap_repetitions=repetitions, bootstrap_seed=seed,
        sign="seed0 minus seed2, paired within saved evaluation state",
        method="stratified source-episode percentile bootstrap; one snapshot per independent episode",
        limits=["equivalence restricted to the declared active-state mixture, horizon, and automatic-serve rule",
                "aggregate equivalence may conceal opposite source-specific effects",
                "95% interval criterion is conservative relative to conventional 90% TOST interval; bootstrap coverage is approximate",
                "failure to establish equivalence does not by itself establish a practically important difference"])
