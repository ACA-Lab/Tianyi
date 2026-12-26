"""Generate a 512 × 512 image from an OpenPose skeleton and a caption on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.synthetic_depth import generate


def load_adapter(config):
    prepare_runtime()
    from tianyi.models.sdxl_base import download_base
    from tianyi.models.sdxl_t2i_adapter import load_pipeline

    base = {"pretrained_model_name_or_path": download_base(), "local_files_only": True}
    return load_pipeline(
        {"base": base, "adapter": config["adapter"]},
        adapter_variant=None,
        device="mlu:0",
    )


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/t2i_adapter_openpose_sdxl/config.json"
    )
    run_cli(load_adapter, generate, config, __doc__)
