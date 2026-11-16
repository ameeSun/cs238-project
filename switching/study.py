"""Freeze final-run choices and reject calibration/final leakage."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping

from .config import Checkpoint, Experiment
from .snapshots import RESTORE_METHOD


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_plan(plan: Dict[str, Any], experiment: Experiment,
                  checkpoints: Mapping[str, Checkpoint], validation: Dict[str, Any]) -> None:
    scope = plan.get("scope", "score-matched")
    if scope not in {"score-matched", "directional-handoff", "full-game-switching"}:
        raise ValueError("Unknown study scope")
    if scope == "directional-handoff":
        if plan["selection"].get("score_matching_asserted") is not False:
            raise ValueError("Directional scope must explicitly disclaim score matching")
        if any(condition.kind != "paired" for condition in experiment.conditions):
            raise ValueError("Directional scope supports paired handoffs and identical-copy controls only")
    if scope == "full-game-switching":
        from .frequency import frequency_layout
        if not plan.get("pilot_audit", {}).get("passed") or plan["pilot_audit"]["exact_copy_episodes"] < 4:
            raise ValueError("Full-game switching requires an audited runtime/copy pilot")
        if len(plan["selection"]["selected_agents"]) != 2:
            raise ValueError("The staged full-game scope requires exactly one agent pair")
        if any(c.kind not in {"solo", "periodic", "random"} for c in experiment.conditions):
            raise ValueError("The full-game scope accepts solo and repeated-switching schedules")
        frequency_layout(experiment, plan["frequency_analysis"])
        if {s.environment for s in experiment.seeds} & set(plan["pilot_environment_seeds"]):
            raise ValueError("Pilot and final episode seeds overlap")
        matching = plan.get("score_matching_report")
        if matching is not None:
            if (not matching["equivalence_established"]
                    or set(matching["agents"]) != set(plan["selection"]["selected_agents"])
                    or matching["checkpoint_hashes"] != {name: checkpoints[name].sha256 for name in matching["agents"]}
                    or matching["ci_low"] is None or not -matching["margin"] < matching["ci_low"] <= matching["ci_high"] < matching["margin"]
                    or {s.environment for s in experiment.seeds} & set(matching["calibration_environment_seeds"])):
                raise ValueError("Matched-policy claims require successful independent solo equivalence evidence")
        elif plan["selection"].get("score_matching_asserted") is not False:
            raise ValueError("Without equivalence evidence, explicitly disclaim score matching")
    if experiment.epsilon not in (0, 0.001):
        raise ValueError("Final study supports epsilon 0.001 and the epsilon-zero diagnostic")
    if experiment.digest() not in plan["experiment_sha256"]:
        raise ValueError("Final configuration was not frozen in the study plan")
    if experiment.game != plan["game"]:
        raise ValueError("Plan and experiment game differ")
    calibration = set(plan["selection"]["calibration_environment_seeds"])
    final = {seed.environment for seed in experiment.seeds}
    if calibration & final:
        raise ValueError("Calibration and final environment seeds overlap")
    chosen = plan["selection"]["selected_agents"]
    if len(chosen) < 2 or len({checkpoints[name].training_seed for name in chosen}) != len(chosen):
        raise ValueError("Selected agents must come from distinct training runs")
    allowed = set(chosen) | set(plan.get("identical_policy_aliases", {}))
    for alias, original in plan.get("identical_policy_aliases", {}).items():
        if original not in chosen or checkpoints[alias].sha256 != checkpoints[original].sha256:
            raise ValueError("Identical-policy aliases must have identical checkpoint hashes")
    if not {a for condition in experiment.conditions for a in condition.agents}.issubset(allowed):
        raise ValueError("Final conditions contain unselected policies")
    for name in allowed:
        if checkpoints[name].game != experiment.game:
            raise ValueError("Checkpoint game differs from the plan")
    for key in ("practical_loss", "runtime_budget_seconds", "storage_budget_bytes", "target_ci_half_width"):
        value = plan[key]
        if scope in {"directional-handoff", "full-game-switching"} and key in {"practical_loss", "target_ci_half_width"} and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Study plan requires a positive finite {key}")
    if plan["branch_randomness"] != "restore-common-starting-rng":
        raise ValueError("Only common starting RNG coupling is implemented")
    if plan["interval_scope"] != "pointwise-descriptive":
        raise ValueError("Confirmatory multiplicity-adjusted inference is not implemented")
    if not validation.get("passed") or not validation.get("dependencies", {}).get("compatible"):
        raise ValueError("Real-ALE validation under the original dependency versions is required")
    if not validation.get("uninterrupted_reference"):
        raise ValueError("Validation must compare restoration and self-switching against uninterrupted control")
    if validation.get("snapshot_restore_method") != RESTORE_METHOD:
        raise ValueError("Validation used a superseded snapshot restoration method")
    if validation["environment"]["game"] != experiment.game:
        raise ValueError("Validation game differs from experiment")
    if validation["environment"]["max_frames"] != experiment.max_frames:
        raise ValueError("Validation episode frame limit differs")
    for identity in allowed:
        if validation["checkpoint_hashes"].get(identity) != checkpoints[identity].sha256:
            raise ValueError(f"Checkpoint not covered by validation: {identity}")
    if experiment.epsilon not in validation["validated_epsilons"]:
        raise ValueError("Exploration setting has not passed validation")


def load_frozen_plan(path: Path, experiment: Experiment, checkpoints: Mapping[str, Checkpoint],
                     manifest_path: Path, validation_path: Path) -> Dict[str, Any]:
    plan = json.loads(path.read_text())
    if "paired_analysis_path" in plan:
        settings_path = Path(plan["paired_analysis_path"])
        if (file_hash(settings_path) != plan["paired_analysis_sha256"]
                or json.loads(settings_path.read_text()) != plan["paired_analysis"]):
            raise ValueError("Paired analysis settings changed after freezing")
    if plan.get("scope") == "full-game-switching":
        settings_path = Path(plan["frequency_analysis_path"])
        if (file_hash(settings_path) != plan["frequency_analysis_sha256"]
                or json.loads(settings_path.read_text()) != plan["frequency_analysis"]):
            raise ValueError("Frequency analysis settings changed after freezing")
    if plan["checkpoint_manifest_sha256"] != file_hash(manifest_path):
        raise ValueError("Checkpoint manifest changed after the plan was frozen")
    if plan["validation_sha256"] != file_hash(validation_path):
        raise ValueError("Validation report changed after the plan was frozen")
    validate_plan(plan, experiment, checkpoints, json.loads(validation_path.read_text()))
    return plan
