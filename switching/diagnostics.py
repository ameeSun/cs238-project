"""One authoritative representation definition and identity."""

from typing import Any, List


REPRESENTATION = "last-frame-7x7-mean-pool-v1"
DISTANCE = "nearest-calibration-solo-euclidean"


def shared_representation(observation: Any) -> List[float]:
    """Fixed 7x7 mean-pooled last grayscale frame, normalized to [0,1]; no fitting."""
    import torch
    with torch.inference_mode():
        frame = observation[:, -1:, :, :].float().div(255)
        return list(torch.nn.functional.avg_pool2d(frame, 12).flatten().tolist())
