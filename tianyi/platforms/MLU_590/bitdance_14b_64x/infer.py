"""Generate images with BitDance-14B-64x on one MLU590."""

from pathlib import Path

import torch
from modeling.t2i_pipeline import BitDanceT2IPipeline

from tianyi.models.bitdance import run
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/bitdance_14b_64x/config.json"


class BitDanceMLU(BitDanceT2IPipeline):
    def generation_to(self, device):
        self.llm_model.to(device)
        self.vision_head.to(device)
        self.embed_vision_mlp.to(device)

    def generate(self, **kwargs):
        try:
            return super().generate(**kwargs)
        finally:
            self.generation_to(self.device)

    def decode_image(self, image_latents, image_size=None, ps=1):
        self.generation_to("cpu")
        torch.mlu.empty_cache()
        return super().decode_image(image_latents, image_size, ps)


def load_pipeline(weights):
    set_precision()
    return BitDanceMLU(model_path=weights, device="mlu:0")


if __name__ == "__main__":
    run(CONFIG, __doc__, load_pipeline)
