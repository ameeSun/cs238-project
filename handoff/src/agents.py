"""Deterministic CPU inference for the two unnormalized SAC policies."""
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)

class Agent:
    def __init__(self, name):
        self.name = name
        self.model = SAC.load(ROOT / 'checkpoints' / name / 'sac-Pendulum-v1.zip',
                              device='cpu', custom_objects={'learning_rate': 0.001,
                                                          'lr_schedule': lambda _: 0.001})
        self.model.policy.set_training_mode(False)

    def act(self, raw_observation):
        inp = np.asarray(raw_observation, dtype=np.float32)
        tensor, _ = self.model.policy.obs_to_tensor(inp)
        with torch.no_grad():
            raw = self.model.policy._predict(tensor, deterministic=True).cpu().numpy().reshape(-1)
        action = self.model.policy.unscale_action(raw).astype(np.float32)
        action = np.clip(action, self.model.action_space.low, self.model.action_space.high)
        return inp, raw, action
