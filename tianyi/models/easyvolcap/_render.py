"""Collect the unquantized HWC render that EasyVolcap's metric consumes."""

from pathlib import Path

import numpy as np
from easyvolcap.engine import EVALUATORS
from easyvolcap.runners.evaluators.volumetric_video_evaluator import (
    VolumetricVideoEvaluator,
)
from easyvolcap.scripts.main import main
from easyvolcap.utils.data_utils import Visualization


@EVALUATORS.register_module()
class RenderCapture(VolumetricVideoEvaluator):
    def evaluate(self, output, batch):
        prediction, reference, _ = self.generate_type(
            output, batch, Visualization.RENDER
        )
        folder = Path(self.result_dir)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "render_arrays.npz",
            prediction=prediction[..., :3].detach().float().cpu().numpy(),
            reference=reference[..., :3].detach().float().cpu().numpy(),
        )
        return {}


if __name__ == "__main__":
    main()
