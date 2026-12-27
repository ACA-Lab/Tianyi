"""Generate images with AsymFLUX.2 Klein 9B on Ascend 910B."""

from pathlib import Path

from tianyi.models.asymflux2_klein_9b.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux2 import RotaryEmbedding


def load(config):
    pipe = load_pipeline(config, device="npu:0")
    pipe.transformer.pos_embed = RotaryEmbedding(pipe.transformer.pos_embed)
    return pipe


if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3] / "models/asymflux2_klein_9b/config.json"
    )
    with cpu_generator():
        run_cli(load, config, __doc__)
