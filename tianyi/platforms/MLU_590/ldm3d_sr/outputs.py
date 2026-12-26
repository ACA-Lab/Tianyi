"""The RGB-D output interface used by the LDM3D-SR pipeline."""

from dataclasses import dataclass

import numpy as np
from diffusers.utils import BaseOutput
from PIL.Image import Image


@dataclass
class LDM3DPipelineOutput(BaseOutput):
    rgb: list[Image] | np.ndarray
    depth: list[Image] | np.ndarray
    nsfw_content_detected: list[bool] | None
