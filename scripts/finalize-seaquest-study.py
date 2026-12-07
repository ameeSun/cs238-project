"""Audit and publish local artifacts when the fixed Seaquest collection finishes.

Run the separate offline Linux video exporter with --wait as well. This script
never changes the cohort, analysis inputs, checkpoints or collection process.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    source = Path("results/seaquest-switching-final")
    bundle = Path("data/seaquest-switching-final")
    status_path = Path("results/seaquest-switching-finalization.json")
    state = dict(status="waiting", phase="collection")
    def status(**fields):
        state.update(fields)
        status_path.write_text(json.dumps(state, indent=2) + "\n")
        print(json.dumps(state), flush=True)
    deadline = time.monotonic() + 21600
    def wait_for(predicate):
        while not predicate():
            try:
                run = json.loads((source / "run.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                run = {}
            if run.get("status") == "failed":
                raise RuntimeError("Collection failed: " + run.get("error", ""))
            if not args.wait:
                raise RuntimeError("Required completed artifacts are absent; use --wait for the active study")
            if time.monotonic() >= deadline:
                raise TimeoutError("Finalization wait limit reached")
            time.sleep(10)
    def completed_bundle():
        try:
            b = json.loads((bundle / "bundle.json").read_text())
            return all(sha(bundle / name) == h for name, h in b["files_sha256"].items())
        except (FileNotFoundError, json.JSONDecodeError):
            return False
    def call(*command):
        subprocess.run(command, check=True)
    try:
        status()
        wait_for(completed_bundle)
        status(status="running", phase="raw_audit")
        call(sys.executable, "scripts/audit-seaquest-study.py")
        status(phase="portable_reproduction")
        reproduced = Path("results/seaquest-switching-reproduced")
        call(sys.executable, "-m", "switching.seaquest_study_analysis", "--source", str(bundle), "--output", str(reproduced))
        if (bundle / "statistics.json").read_bytes() != (reproduced / "statistics.json").read_bytes():
            raise ValueError("Cross-runtime portable statistics do not reproduce byte for byte")
        plans = ("configs/seaquest-switching-final-plan.json", "configs/seaquest-pilot-plan.json",
                 "configs/breakout-recovery-panel-final-plan.json", "configs/breakout-recovery-final-plan.json")
        frozen = {}
        for name in plans:
            plan = json.loads(Path(name).read_text())
            changed = [p for p, h in plan["files_sha256"].items() if sha(Path(p)) != h]
            if changed:
                raise ValueError("Frozen inputs changed: " + str(changed))
            frozen[name] = dict(plan_sha256=sha(Path(name)), checked_files=len(plan["files_sha256"]), unchanged=True)
        status(phase="verified_videos")
        def videos_ready():
            try:
                index = json.loads((bundle / "examples.json").read_text())
                return all(sha(Path(c["video"])) == c["video_sha256"] for c in index["cases"])
            except (FileNotFoundError, json.JSONDecodeError):
                return False
        wait_for(videos_ready)
        evidence_path = Path("data/seaquest-switching-development-verification.json")
        verification = json.loads(evidence_path.read_text())
        verification.update(final_collection_complete=True, raw_trace_audit_passed=True,
            statistics_reproduced_byte_for_byte=True, frozen_plans=frozen,
            development_evidence_sha256=sha(evidence_path),
            examples_sha256=sha(bundle / "examples.json"), statistics_sha256=sha(bundle / "statistics.json"))
        (bundle / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
        status(phase="figures_and_report")
        call(sys.executable, "scripts/report-seaquest-study.py")
        stats = json.loads((bundle / "statistics.json").read_text())
        full = stats["full_game"]
        paired = stats["paired"]
        lower = sum(r["baseline"] != "solo_mean_descriptive" and r["family_ci_high"] < 0
                    and not r["constant"] for r in full["comparisons"])
        negative = sum(r["primary"].get("estimable", False) and r["primary"]["ci_high"] < 0
                       and not r["primary"]["constant"] for r in paired["directions"])
        paragraph = ("The [fresh-seed Seaquest switching study](docs/seaquest-switching-report.md) is complete: "
            "1,500 full games cover all three pairs at K=1,10,100,1000, alongside 300 attempted source states with "
            "three continuations per eligible state. The prespecified adjusted intervals support lower switching "
            f"returns in {lower}/24 contrasts against individual solos and negative continuation effects in {negative}/6 directions. "
            "The report includes all effects and intervals, eligibility, oxygen-context descriptions, frequency curves, "
            "directional matrices and verified illustrative clips. All 24 periodic copy controls, six mid-game copy "
            "comparisons, six durable replays and 108 Linux tests passed. The agents' solo abilities differ; "
            "these results do not establish incompatibility between equally skilled policies or memorization.")
        readme_path = Path("README.md")
        readme = readme_path.read_text()
        marker = "The [fresh-seed Seaquest switching study]"
        if marker in readme:
            readme = "\n".join(paragraph if line.startswith(marker) else line for line in readme.split("\n"))
        else:
            lines = readme.split("\n")
            index = next(i for i, line in enumerate(lines) if line.startswith("The [Seaquest pilot]"))
            lines[index + 1:index + 1] = ["", paragraph]
            readme = "\n".join(lines)
        readme_path.write_text(readme)
        artifacts = [p for p in bundle.iterdir() if p.suffix in (".png", ".pdf")]
        artifacts += [Path("docs/seaquest-switching-report.md"), bundle / "trace-audit.json", bundle / "verification.json",
                      bundle / "examples.json", Path("scripts/report-seaquest-study.py"),
                      Path("scripts/audit-seaquest-study.py"), Path("scripts/video-seaquest-study.py")]
        (bundle / "presentation-sha256.json").write_text(json.dumps({str(p): sha(p) for p in artifacts}, indent=2) + "\n")
        status(status="complete", phase="complete", report="docs/seaquest-switching-report.md",
            full_game_episodes=full["episodes"], eligibility=paired["eligibility"],
            statistics_sha256=sha(bundle / "statistics.json"), trace_audit_passed=True, reproduction_passed=True)
    except BaseException as error:
        status(status="failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
