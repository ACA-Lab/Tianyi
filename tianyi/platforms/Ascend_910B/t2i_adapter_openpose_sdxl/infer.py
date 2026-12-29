"""Generate from an OpenPose map with the SDXL T2I Adapter on Ascend 910B."""

from pathlib import Path
from unittest.mock import patch

from diffusers.pipelines.t2i_adapter import pipeline_stable_diffusion_xl_adapter
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_base import download_base
from tianyi.models.sdxl_t2i_adapter import load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def load_adapter(config):
    base = {"pretrained_model_name_or_path": download_base(), "local_files_only": True}
    return load_pipeline(
        {"base": base, "adapter": config["adapter"]},
        adapter_variant=None,
        device="npu:0",
    )


def generate(pipe, request, sampling):
    with Image.open(request["image"]) as condition:
        image = condition.convert("RGB")
    with patch.object(pipeline_stable_diffusion_xl_adapter, "randn_tensor", sfu_noise):
        sample_image(pipe, request, sampling, image, generator_device="cpu")


if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/t2i_adapter_openpose_sdxl/config.json"
    )
    run_cli(load_adapter, generate, config, __doc__)
