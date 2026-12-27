"""Try on a flat-lay top with FASHN VTON 1.5 on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch
from fashn_human_parser import FashnHumanParser
from fashn_vton import TryOnPipeline

from tianyi.models.fashn_vton_15.infer import edit, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


class AscendTryOn(TryOnPipeline):
    def __init__(self, weights_dir, parser_dir):
        self.parser_dir = parser_dir
        super().__init__(weights_dir=str(weights_dir), device="npu:0")

    def _setup_hp_model(self):
        self.hp_model = FashnHumanParser(model_id=self.parser_dir, device="cpu")

    @staticmethod
    def initial_noise(shape, *, device, dtype):
        return draw_noise(
            shape, generator=torch.default_generator, device=device, dtype=dtype
        )


if __name__ == "__main__":
    use_fp32()
    run_cli(
        partial(load_pipeline, pipeline_cls=AscendTryOn),
        edit,
        Path(__file__).resolve().parents[3] / "models/fashn_vton_15/config.json",
        __doc__,
        image_count=2,
        prompt_required=False,
    )
