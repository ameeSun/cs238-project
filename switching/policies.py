"""Load pinned upstream inference and environment components without modifying them."""

import copy
import hashlib
import importlib.util
import importlib
import sys
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional

from .config import Checkpoint
from .upstream import REVISION, verify
from .snapshots import RESTORE_METHOD


def load_upstream(root: Path) -> ModuleType:
    verify(root)
    for name, filename in (("ale_env", "ale_env.py"), ("switching_upstream_play", "play.py")):
        path = (root / filename).resolve()
        if name in sys.modules:
            if Path(str(sys.modules[name].__file__)).resolve() != path:
                raise ValueError(f"Conflicting module already imported: {name}")
            continue
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load upstream {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules["switching_upstream_play"]


class TorchPolicy:
    def __init__(self, upstream: ModuleType, checkpoint: Checkpoint, actions: int) -> None:
        import torch
        checkpoint.verify()
        self.torch = torch
        self.upstream = upstream
        self.model = upstream.AtariNet(actions)
        loaded = upstream._load_checkpoint(checkpoint.path, device="cpu")
        self.model.load_state_dict(loaded["estimator_state"])
        self.model.eval()
        self.model.requires_grad_(False)

    def act(self, observation: Any, epsilon: float) -> int:
        with self.torch.inference_mode():
            action, _ = self.upstream._epsilon_greedy(observation, self.model, eps=epsilon)
        return int(action)

    def greedy(self, observation: Any) -> int:
        with self.torch.inference_mode():
            return int(self.model(observation).max(1)[1].item())

    def identical_copy(self) -> "TorchPolicy":
        other = copy.copy(self)
        other.model = copy.deepcopy(self.model)
        return other


class ALEEnvironment:
    snapshot_method = RESTORE_METHOD

    def __init__(self, upstream: ModuleType, game: str, seed: int, max_frames: int = 108000) -> None:
        self.upstream, self.game, self.seed = upstream, game, seed
        self.max_frames = max_frames
        self.wrapped = self._make_environment()
        self.decisions = 0
        self.action_history: List[int] = []

    def _make_environment(self) -> Any:
        return self.upstream.ALEModern(self.game, self.seed, device="cpu", sdl=False,
                                       clip_rewards_val=False, max_episode_length=self.max_frames)

    def reset(self) -> Any:
        self.decisions = 0
        self.action_history = []
        return self.wrapped.reset()

    def step(self, action: int) -> Any:
        if action not in self.wrapped.actions:
            raise ValueError(f"Invalid requested action: {action}")
        result = self.wrapped.step(action)
        self.decisions += 1
        self.action_history.append(action)
        return result

    def capture(self) -> Dict[str, Any]:
        # ALE 0.7.4 clones RNG but omits StellaEnvironment's previous sticky
        # actions. Keep its clone only as a state-equality check, not a restore.
        return {"ale": self.wrapped.ale.cloneSystemState(),
                "buffer": [frame.clone() for frame in self.wrapped.state_buffer],
                "actions": tuple(self.action_history),
                "decisions": self.decisions, "status": copy.deepcopy(self.status())}

    def restore(self, state: Dict[str, Any]) -> None:
        import torch
        self.wrapped.close()
        self.wrapped = self._make_environment()
        self.wrapped.reset()
        actions = state["actions"]
        # Emulate the exact history to reconstruct sticky actions and ALE RNG.
        # Observation reads have no effect on emulation; only the final window
        # needs the original resize/max-pool/stack work to rebuild the deque.
        split = max(0, len(actions) - self.wrapped.window)
        for action in actions[:split]:
            for _ in range(4):
                self.wrapped.ale.act(self.wrapped.actions[action])
                if self.wrapped.ale.game_over():
                    raise RuntimeError("Reconstruction ended before the captured state")
        for action in actions[split:]:
            self.wrapped.step(action)
        self.action_history = list(actions)
        self.decisions = state["decisions"]
        if self.wrapped.ale.cloneSystemState() != state["ale"]:
            raise RuntimeError("Reconstruction did not reproduce emulator/RNG state")
        if (len(self.wrapped.state_buffer) != len(state["buffer"])
                or not all(torch.equal(a, b) for a, b in zip(self.wrapped.state_buffer, state["buffer"]))):
            raise RuntimeError("Reconstruction did not reproduce observation history")
        if self.status() != state["status"]:
            raise RuntimeError("Reconstruction did not restore counters, lives, or termination state")

    def status(self) -> Dict[str, Any]:
        ale = self.wrapped.ale
        frames = int(ale.getEpisodeFrameNumber())
        done = bool(ale.game_over())
        reason = None
        if done:
            reason = "frame_limit_or_game_over" if frames >= self.max_frames else "game_over"
        return {"frames": frames, "lives": int(ale.lives()), "termination_reason": reason}

    def metadata(self) -> Dict[str, Any]:
        ale_env = sys.modules["ale_env"]
        rom = Path(ale_env._get_rom(self.wrapped.game_name))
        return {"game": self.wrapped.game_name, "rom_sha256": hashlib.sha256(rom.read_bytes()).hexdigest(),
                "rom_name": rom.name, "action_mapping": {str(k): int(v) for k, v in self.wrapped.actions.items()},
                "sticky_action_probability": self.wrapped.sticky_action_p,
                "history_length": self.wrapped.window, "action_repeat": 4,
                "max_frames": self.max_frames, "reward_clipping": False,
                "upstream_revision": REVISION, "device": "cpu"}

    def rgb(self) -> Any:
        return self.wrapped.ale.getScreenRGB()

    def close(self) -> None:
        self.wrapped.close()


def dependency_report() -> Dict[str, Any]:
    expected = {"torch": "1.11.0", "numpy": "1.22.3", "gym": "0.23.1",
                "ale-py": "0.7.4", "opencv-python": "4.5.3.56", "AutoROM": "0.4.2"}
    installed: Dict[str, Optional[str]] = {}
    for package in expected:
        try:
            installed[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed[package] = None
    matches = {name: str(installed[name]).split("+")[0] == version
               for name, version in expected.items()}
    import_errors = {}
    for module in ("numpy", "torch", "gym", "ale_py", "cv2"):
        try:
            importlib.import_module(module)
        except (ImportError, OSError) as error:
            import_errors[module] = str(error)
    versions_match = sys.version_info[:2] == (3, 9) and all(matches.values())
    return {"python": sys.version, "expected": expected, "installed": installed,
            "matches_original_versions": versions_match,
            "runtime_import_errors": import_errors, "compatible": versions_match and not import_errors,
            "all_installed": {dist.metadata["Name"]: dist.version for dist in metadata.distributions()},
            "matches": matches,
            "note": "Version equality alone does not verify ALE build, inference, or snapshot fidelity."}
