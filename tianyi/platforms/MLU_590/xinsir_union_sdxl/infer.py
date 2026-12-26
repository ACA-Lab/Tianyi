"""Generate SDXL images from depth maps with Xinsir ControlNet Union on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.xinsir_union_sdxl.infer import generate_from_map
from tianyi.models.xinsir_union_sdxl.infer import load_dpm_pipeline as load
from tianyi.platforms.MLU_590.controlnet import configure


def load_dpm_pipeline(config):
    configure()
    return load(config, offload_device="mlu:0")


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/xinsir_union_sdxl/config.json"
    )
    run_cli(load_dpm_pipeline, generate_from_map, config, __doc__)
