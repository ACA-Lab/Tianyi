"""Generate images with Z-Image-Turbo on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.z_image_rope import install_complex_cpu

CONFIG = Path(__file__).resolve().parents[3] / "models/z_image_turbo/config.json"


def load_pipeline(config):
    from diffusers import ZImagePipeline
    from huggingface_hub import snapshot_download

    torch.mlu.set_device(0)
    torch.set_num_threads(4)
    set_precision()
    install_complex_cpu()
    source = snapshot_download(**config["checkpoint"])
    pipe = ZImagePipeline.from_pretrained(
        source,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
        local_files_only=True,
    )
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
