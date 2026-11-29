"""Verify the frozen study's portable statistics after canonical JSON serialization."""

import argparse
import json
from pathlib import Path
from typing import Any

from . import analysis
from .config import Experiment
from .frequency import frequency_statistics
from .serve_frequency import RULE
from .study import file_hash


def equal_serialized(left: Any, right: Any) -> bool:
    """JSON persists tuples as arrays; compare the persisted representation."""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def reproduce(directory: Path) -> None:
    bundle = json.loads((directory / "bundle.json").read_text())
    required = {"frequency-report.json", "run.json", "episodes.jsonl", "analysis-settings.json",
                "frozen-plan.json", "return-summary.json", "summary.csv", "summary.json"}
    if set(bundle["files_sha256"]) != required:
        raise ValueError("Incomplete serve-frequency result bundle")
    for name, expected in bundle["files_sha256"].items():
        if file_hash(directory / name) != expected:
            raise ValueError("Portable artifact changed: " + name)
    manifest = json.loads((directory / "run.json").read_text())
    if manifest["serve_rule"] != RULE or not manifest["serve_audit"]["passed"] or not manifest["fullgame_audit"]["passed"]:
        raise ValueError("Require completed standardized-serve and trajectory audits")
    exp = Experiment.from_dict(manifest["configuration"])
    settings = json.loads((directory / "analysis-settings.json").read_text())
    episodes = analysis.read_records([directory / "episodes.jsonl"])
    result = frequency_statistics(episodes, exp, settings)
    saved = json.loads((directory / "frequency-report.json").read_text())
    if any(not equal_serialized(saved[k], v) for k, v in result.items()):
        raise ValueError("Primary switching contrasts do not reproduce")
    summary = analysis.summarize(episodes, 2026, 20000, .05)
    if not equal_serialized(summary, json.loads((directory / "return-summary.json").read_text())):
        raise ValueError("Return summaries do not reproduce")
    print(json.dumps(dict(numerical_reproduction="passed", primary_contrasts=result["family_size"],
        return_summaries=len(summary), episodes=len(episodes), emulator_audit_repeated=False)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    reproduce(args.bundle)


if __name__ == "__main__":
    main()
