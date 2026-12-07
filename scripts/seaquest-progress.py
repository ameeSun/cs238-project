"""Read live progress without examining or changing experimental outcomes."""

import json
from pathlib import Path
import time


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def count(path, marker):
    total, carry = 0, b""
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            block = carry + block
            total += block.count(marker)
            carry = block[-(len(marker) - 1):]
    return total


def main():
    root = Path("results/seaquest-switching-final")
    run = read(root / "run.json")
    full = attempted = 0
    active = []
    for path in sorted((root / "shards").glob("*/run.json")):
        shard = read(path)
        if not shard:
            continue
        if shard["status"] == "complete":
            full += shard["full_episodes"]
            attempted += shard["source_attempts"]
        else:
            raw = path.parent / "records.jsonl"
            if not raw.exists():
                continue
            is_full = shard["task"]["kind"] == "full"
            finished = count(raw, b'"type": "episode"' if is_full else b'"type": "eligibility"')
            if is_full:
                full += finished
            else:
                attempted += finished
            active.append(dict(shard=path.parent.name, status=shard["status"],
                completed=finished, last_trace_write_seconds_ago=round(time.time() - raw.stat().st_mtime, 1)))
    print(json.dumps(dict(collection_status=run.get("status", "unknown"),
        full_games=dict(completed=full, planned=1500), source_attempts=dict(completed=attempted, planned=300),
        active_shards=active, finalization=read(Path("results/seaquest-switching-finalization.json"))), indent=2))


if __name__ == "__main__":
    main()
