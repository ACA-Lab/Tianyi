"""Generate images with Hotshot SDXL-512 on Ascend 910B."""

from pathlib import Path

from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu


def load_hotshot(config):
    pipe = load_pipeline(config, device="npu:0")
    use_exact_geglu(pipe.unet)
    return pipe


if __name__ == "__main__":
    use_fp32()
    config = Path(__file__).resolve().parents[3] / "models/hotshot_sdxl_512/config.json"
    with cpu_generator():
        run_cli(load_hotshot, config, __doc__)
