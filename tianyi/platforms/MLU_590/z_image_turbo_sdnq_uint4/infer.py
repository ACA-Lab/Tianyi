"""Run the SDNQ uint4 checkpoint of Z-Image-Turbo on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/z_image_turbo_sdnq_uint4/config.json"
)


def load_pipeline(config):
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    import sdnq  # noqa: F401 - registers the quantizer before loading the checkpoint
    from diffusers import ZImagePipeline

    from tianyi.platforms.MLU_590.z_image_rope import install

    torch.set_num_threads(4)
    set_precision()
    install()
    pipe = ZImagePipeline.from_pretrained(
        download_files(**config["checkpoint"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
