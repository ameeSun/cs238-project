"""Exploratory home-policy advantage, preserving paired saved-state returns."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .analysis import clustered_mean_ci
from .launch_analysis import CATEGORIES
from .study import file_hash


SOURCES = ("seed0", "seed2")


def score_band(score: float) -> str:
    if score < 25:
        return "<25"
    if score < 50:
        return "25-49"
    return "50-99" if score < 100 else "100+"


def stratum(state: Dict[str, Any]) -> Tuple[str, str, int]:
    return state["context"], score_band(state["prefix_reward"]), state["status"]["lives"]


def home_statistics(bank: Sequence[Dict[str, Any]], pairs: Sequence[Dict[str, Any]],
                    repetitions: int = 20000, seed: int = 2026) -> Dict[str, Any]:
    states = {r["case_id"]: r for r in bank}
    if len(states) != len(bank):
        raise ValueError("Duplicate state case")
    expected = {(s["case_id"], stage) for s in bank if s["eligible"] and s["context"] in CATEGORIES
                for stage in (("natural", "standardized_launch") if s["context"] == "waiting_launch" else ("natural",))}
    seen = set()
    for row in pairs:
        pair_key = row["case_id"], row["stage"]
        if pair_key not in expected or pair_key in seen:
            raise ValueError("Unexpected or duplicate paired outcome")
        seen.add(pair_key)
        state = states[row["case_id"]]
        if (row["source"] != state["source"] or row["target"] != state["target"]
                or row["source_episode"] != state["source_episode"] or row["category"] != state["context"]
                or row["source"] not in SOURCES or row["target"] not in SOURCES
                or row["source"] == row["target"]
                or not all(math.isfinite(row[k]) for k in ("continue_return", "handoff_return", "delta"))
                or row["delta"] != row["handoff_return"] - row["continue_return"]):
            raise ValueError("Paired outcome differs from its source state or return difference")
    if seen != expected:
        raise ValueError("Incomplete paired outcomes")
    natural = [r for r in pairs if r["stage"] == "natural"]
    counts = {source: Counter(stratum(states[r["case_id"]]) for r in natural if r["source"] == source)
              for source in SOURCES}
    shared = sorted(set(counts[SOURCES[0]]) & set(counts[SOURCES[1]]))
    # Outcome-independent coarsened strata; missing/sparse cells are never filled by relaxing matching.
    family_size = 10 + 2 * len(shared) + 2

    def estimate(rows: List[Dict[str, Any]], source: str, label: str) -> Dict[str, Any]:
        values = [(r["source_episode"], r["continue_return"] - r["handoff_return"]) for r in rows]
        ci = (clustered_mean_ci(values, seed, repetitions, .05 / family_size) if rows else
              dict(mean=None, ci_low=None, ci_high=None))
        return dict(source=source, comparison=label, states=len(rows),
            source_episodes=len({r["source_episode"] for r in rows}),
            V_own=statistics.mean(r["continue_return"] for r in rows) if rows else None,
            V_other=statistics.mean(r["handoff_return"] for r in rows) if rows else None,
            home_advantage=ci["mean"], ci_low=ci["ci_low"], ci_high=ci["ci_high"],
            sparse=len({r["source_episode"] for r in rows}) < 10)

    summary = []
    for source in SOURCES:
        own = [r for r in natural if r["source"] == source]
        summary.append(estimate(own, source, "all_classified_natural"))
        for category in CATEGORIES:
            summary.append(estimate([r for r in own if r["category"] == category], source, category))
        normalized = [r for r in pairs if r["source"] == source and r["stage"] == "standardized_launch"]
        summary.append(estimate(normalized, source, "common_launch_from_waiting"))
    overlap = []
    for key in sorted(set(counts[SOURCES[0]]) | set(counts[SOURCES[1]])):
        overlap.append(dict(category=key[0], score_band=key[1], lives=key[2],
            counts={source: counts[source][key] for source in SOURCES}, shared=key in shared,
            adequately_supported=all(counts[source][key] >= 10 for source in SOURCES)))
    matching_rows = []
    for key in shared:
        for source in SOURCES:
            rs = [r for r in natural if r["source"] == source and stratum(states[r["case_id"]]) == key]
            result = estimate(rs, source, "shared_progress_stratum")
            result.update(category=key[0], score_band=key[1], lives=key[2],
                          overlap_mass=min(counts[s][key] for s in SOURCES))
            matching_rows.append(result)
    mass = sum(min(counts[s][key] for s in SOURCES) for key in shared)
    standardized = []
    for source in SOURCES:
        rows = [r for r in matching_rows if r["source"] == source]
        adequate = bool(rows) and all(not r["sparse"] for r in rows)
        def weighted(field: str) -> Any:
            return sum(r[field] * r["overlap_mass"] for r in rows) / mass if mass else None
        standardized.append(dict(source=source, overlap_mass=mass, shared_strata=len(shared),
            V_own=weighted("V_own"), V_other=weighted("V_other"), home_advantage=weighted("home_advantage"),
            # Weighted sums of simultaneous stratum bounds are conservative for fixed overlap weights.
            ci_low=weighted("ci_low") if adequate else None,
            ci_high=weighted("ci_high") if adequate else None,
            inference_supported=adequate,
            warning=None if adequate else "Insufficient source episodes in shared progress strata"))
    return dict(summary=summary, overlap=overlap, matched_strata=matching_rows, standardized=standardized,
        family_size=family_size, repetitions=repetitions, seed=seed, exploratory=True,
        sign="own continuation minus receiving-policy continuation; positive favors home policy",
        distribution="fixed decision 1000, conditional on survival and successful category classification",
        estimand="up to 1000 decisions of unclipped continuation reward, stopping at episode termination",
        matching="category x score band (<25,25-49,50-99,100+) x exact lives; shared fixed weights proportional to min source count",
        uncertainty="source-episode paired bootstrap; Bonferroni across ten marginal, two per shared stratum, and two standardized contrasts",
        limitations=["post-hoc analysis of existing outcomes", "observational source-state distributions",
                     "common-launch states form an intervened distribution, not natural on-policy states",
                     "coarse matching leaves latent ball, paddle, brick, and trajectory differences",
                     "two policies; solo-score equivalence unestablished; no training-state coverage claim"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("data/breakout-controlled-launch"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = json.loads((args.bundle / "bundle.json").read_text())
    for name, expected in provenance["files_sha256"].items():
        if file_hash(args.bundle / name) != expected:
            raise ValueError("Input bundle checksum changed: " + name)
    bank = [json.loads(x) for x in (args.bundle / "bank.jsonl").read_text().splitlines()]
    pairs = [json.loads(x) for x in (args.bundle / "paired.jsonl").read_text().splitlines()]
    result = home_statistics(bank, pairs)
    result["input_bundle_sha256"] = file_hash(args.bundle / "bundle.json")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "home-report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(summary=result["summary"], standardized=result["standardized"]), indent=2))


if __name__ == "__main__":
    main()
