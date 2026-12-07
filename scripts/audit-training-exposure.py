"""Inspect the three trusted local checkpoints without importing Atari or Torch."""

from collections import OrderedDict
import gzip
import hashlib
import io
import json
from pathlib import Path
import pickle
import zipfile


class MetadataReader(pickle.Unpickler):
    """Read known tensor metadata only; never load tensor payloads or arbitrary globals."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, shape, stride, requires_grad, hooks: dict(kind="tensor", shape=list(shape))
        if (module, name) == ("torch", "FloatStorage"):
            return "torch.FloatStorage"
        raise ValueError("Unsupported checkpoint metadata global: " + module + "." + name)

    def persistent_load(self, identifier):
        return dict(kind="storage", key=identifier[2], elements=identifier[4])


def main():
    manifest = json.loads(Path("configs/checkpoints.json").read_text())
    records = []
    for entry in manifest["checkpoints"]:
        path = Path(entry["path"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError("Checkpoint changed: " + str(path))
        with gzip.open(path, "rb") as stream:
            raw = stream.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            name = next(n for n in archive.namelist() if n.endswith("data.pkl"))
            payload = MetadataReader(io.BytesIO(archive.read(name))).load()
        if set(payload) != {"step", "estimator_state"}:
            raise ValueError("Unexpected checkpoint fields: inspect before classifying exposure availability")
        if not all(v["kind"] == "tensor" for v in payload["estimator_state"].values()):
            raise ValueError("Unexpected estimator data")
        records.append(dict(agent=entry["identity"], checkpoint=str(path), sha256=digest,
            top_level_keys=list(payload), training_step=payload["step"],
            parameter_shapes={name: value["shape"] for name, value in payload["estimator_state"].items()},
            contains_training_observation_history=False, contains_replay_buffer=False))
    output = Path("data/training-exposure-audit")
    output.mkdir(parents=True, exist_ok=True)
    result = dict(scope="The three exact local checkpoints used in the evaluation; not an exhaustive search for unpublished training data",
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), checkpoints=records,
        direct_training_exposure_test_possible_from_these_artifacts=False,
        reason="Only training step and estimator parameters are stored. Evaluation trajectories cannot identify original training-state membership.",
        new_training_started=False, authors_contacted=False)
    (output / "audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"checked_agents": [r["agent"] for r in records], "direct_exposure_test_possible": False}))


if __name__ == "__main__":
    main()
