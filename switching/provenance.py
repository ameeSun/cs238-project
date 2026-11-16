"""Stable identities for analyses that may contain reused controller names."""

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass(frozen=True, order=True)
class Panel:
    game: str
    split: str
    epsilon: float
    config_sha256: str
    checkpoint_set_sha256: str
    environment_sha256: str

    @classmethod
    def from_record(cls, row: Dict[str, Any]) -> "Panel":
        return cls(row["game"], row["split"], row["epsilon"], row["config_sha256"],
                   row.get("checkpoint_set_sha256", "unrecorded"),
                   row.get("environment_sha256", "unrecorded"))

    def fields(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_run_manifest(cls, manifest: Dict[str, Any]) -> "Panel":
        return cls.from_record(dict(manifest["configuration"],
            config_sha256=manifest["configuration_sha256"],
            checkpoint_set_sha256=manifest["checkpoint_set_sha256"],
            environment_sha256=manifest["environment_sha256"]))

    def filename(self) -> str:
        return f"{self.game}-{self.split}-eps{self.epsilon}-{self.config_sha256[:8]}-{self.checkpoint_set_sha256[:8]}-{self.environment_sha256[:8]}"
