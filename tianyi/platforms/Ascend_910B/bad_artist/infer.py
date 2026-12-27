from functools import partial
from pathlib import Path

from tianyi.models.bad_artist.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = Path(__file__).resolve().parents[3] / "models/bad_artist/config.json"
    with cpu_generator():
        run_cli(
            partial(load_pipeline, device="npu:0"),
            config,
            "Generate an image with the Bad Artist embedding.",
            allow_negative_prompt=True,
        )
