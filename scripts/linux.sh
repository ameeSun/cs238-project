#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -eq 0 ]]; then
  set -- doctor
fi

# Evaluation is offline; fetch upstream sources and licensed assets on the host.
exec docker --context "${ATARI_DOCKER_CONTEXT:-colima-atari-study}" run --rm \
  --platform linux/amd64 --network none --cpus 2 --memory 3g \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=${project_dir},dst=/workspace" \
  cs238-atari:modern python -m switching "$@"
