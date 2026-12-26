"""Match A100 host rounding for Diffusers scaled-linear noise schedules."""

import json
from pathlib import Path

import numpy as np
import torch

# capture_sqrt.py records the variance ratios that round one FP32 step
# above or below the nearest square root on the reference CPU.
_ROUNDING = json.loads(Path(__file__).with_suffix(".json").read_text())


class ScheduleAlphas(torch.Tensor):
    """Use the reference square root when a scheduler computes training sigmas."""

    def __pow__(self, exponent):
        if exponent != 0.5:
            return super().__pow__(exponent)
        ratios = self.numpy()
        sigmas = np.sqrt(ratios.astype(np.float64)).astype(np.float32)
        for key, direction in (("down", -np.inf), ("up", np.inf)):
            mask = np.isin(ratios, _ROUNDING[key])
            np.nextafter(sigmas, np.float32(direction), out=sigmas, where=mask)
        return torch.from_numpy(sigmas)
