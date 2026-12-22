"""Generate images with Replicant v1.0 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import apply_fp16_bias, prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/replicant_v1_0/config.json"


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.replicant_v1_0 import infer

    return apply_fp16_bias(infer.load_pipeline(config, device="mlu:0"))


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
