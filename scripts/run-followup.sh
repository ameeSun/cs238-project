#!/usr/bin/env bash
# Fixed prospective follow-up. Outputs must be new; failures stop the workflow.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--check-only" ) ]]; then
  echo 'Usage: bash scripts/run-followup.sh [--check-only]' >&2
  exit 2
fi
python3 - <<'PY'
import json
from pathlib import Path
from switching.study import file_hash
plan = json.loads(Path('configs/breakout-followup-preregistration.json').read_text())
for name, expected in plan['files_sha256'].items():
    if file_hash(Path(name)) != expected:
        raise SystemExit('Frozen follow-up file changed: ' + name)
PY
if [[ ! -f results/breakout-frequency-pilot/run.json || ! -f results/breakout-frequency-pilot/records.jsonl ]]; then
  echo 'Missing audited pilot traces. Run the pilot configuration before starting the follow-up.' >&2
  exit 1
fi
if [[ "${1:-}" == "--check-only" ]]; then
  echo 'Frozen follow-up files and pilot prerequisites verified; no experiments started.'
  exit 0
fi
study_output="results/breakout-followup"
mkdir -p results
mkdir "$study_output"
evaluate() { bash scripts/linux.sh "$@"; }

evaluate run --manifest configs/checkpoints.json \
  --config configs/breakout-matching-calibration.json \
  --output "$study_output/calibration" --max-seconds 14400 --max-bytes 8589934592
evaluate match-scores --manifest configs/checkpoints.json \
  --config configs/breakout-matching-calibration.json --rule configs/breakout-matching-rule.json \
  --run "$study_output/calibration" --output "$study_output/matching.json"

frequency_plan="configs/breakout-frequency-plan.json"
if python3 - "$study_output/matching.json" <<'PY'
import json, sys
sys.exit(0 if json.load(open(sys.argv[1]))['equivalence_established'] else 1)
PY
then
  evaluate freeze --scope full-game-switching --manifest configs/checkpoints.json \
    --selection configs/breakout-frequency-agents.json --validation docs/breakout-validation-replay.json \
    --configs configs/breakout-frequency-final.json --pilot-run results/breakout-frequency-pilot \
    --analysis-settings configs/breakout-frequency-analysis.json --matching-report "$study_output/matching.json" \
    --practical-loss 10 --target-ci 10 --max-seconds 14400 --max-bytes 8589934592 \
    --output "$study_output/frequency-matched-plan.json"
  frequency_plan="$study_output/frequency-matched-plan.json"
  evaluate freeze --manifest configs/checkpoints.json --selection "$study_output/matching.json" \
    --validation docs/breakout-validation-replay.json --configs configs/breakout-matched-paired.json \
    --analysis-settings configs/breakout-matched-analysis.json --practical-loss 10 --target-ci 10 \
    --max-seconds 7200 --max-bytes 4294967296 --output "$study_output/paired-plan.json"
fi

evaluate run --manifest configs/checkpoints.json --config configs/breakout-frequency-final.json \
  --plan "$frequency_plan" --validation docs/breakout-validation-replay.json --output "$study_output/frequency"
evaluate analyze-frequency --run "$study_output/frequency" --config configs/breakout-frequency-final.json \
  --settings configs/breakout-frequency-analysis.json --plan "$frequency_plan" \
  --output "$study_output/frequency-analysis" --plots

if [[ -f "$study_output/paired-plan.json" ]]; then
  evaluate run --manifest configs/checkpoints.json --config configs/breakout-matched-paired.json \
    --plan "$study_output/paired-plan.json" --validation docs/breakout-validation-replay.json \
    --output "$study_output/paired"
  evaluate analyze-matched --run "$study_output/paired" --config configs/breakout-matched-paired.json \
    --plan "$study_output/paired-plan.json" --manifest configs/checkpoints.json \
    --validation docs/breakout-validation-replay.json --output "$study_output/paired-analysis" --plots
else
  echo 'Solo-score equivalence was not established. Matched-policy handoff experiments were skipped.'
fi
