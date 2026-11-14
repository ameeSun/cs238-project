"""Fetch only the upstream sources needed for inference, pinned by revision."""

import base64
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict


REVISION = "263f877a3a77b37481af657415e53fa694035726"
REPOSITORY = "floringogianu/atari-agents"
SOURCE_FILES = ("play.py", "ale_env.py", "environment.yml", "README.md")
SOURCE_SHA256 = {
    "play.py": "4f1d0acebed436da4fabeb792982e4f612b965e400e7976ff190a74bab0bebdd",
    "ale_env.py": "cafac901eca5113a20fd59b0e7083ce5284acca67af8f477c15e98a627a17754",
    "environment.yml": "6ee3f38a61c5fae8eb4a4899616ec64baf3c8caad929b8195f5555f63709323a",
    "README.md": "3aed9657b659151ce324e3ef47f831d1f20e3cad9fd3e450f86cf150bb78beaf",
}


def fetch(destination: Path) -> Dict[str, str]:
    """Use authenticated gh access; keep original sources unmodified."""
    destination.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in SOURCE_FILES:
        response = subprocess.check_output([
            "gh", "api", f"repos/{REPOSITORY}/contents/{name}?ref={REVISION}",
        ])
        content = base64.b64decode(json.loads(response)["content"])
        (destination / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
        if hashes[name] != SOURCE_SHA256[name]:
            raise ValueError(f"Downloaded source differs from pinned content: {name}")
    (destination / "provenance.json").write_text(json.dumps({
        "repository": REPOSITORY, "revision": REVISION, "sha256": hashes,
    }, indent=2) + "\n")
    readme = (destination / "README.md").read_text()
    start = readme.find("@misc{gogianu2022agents")
    if start < 0:
        start = readme.find("@article{gogianu2022agents")
    if start >= 0:
        end = readme.index("\n}", start) + 2
        (destination / "citation.bib").write_text(readme[start:end] + "\n")
    return hashes


def verify(destination: Path) -> Dict[str, str]:
    manifest = json.loads((destination / "provenance.json").read_text())
    if manifest["revision"] != REVISION or manifest["repository"] != REPOSITORY:
        raise ValueError("Upstream source revision does not match the pinned study version")
    for name in SOURCE_FILES:
        digest = hashlib.sha256((destination / name).read_bytes()).hexdigest()
        if manifest["sha256"][name] != digest or digest != SOURCE_SHA256[name]:
            raise ValueError(f"Modified upstream source: {name}")
    return dict(manifest["sha256"])
