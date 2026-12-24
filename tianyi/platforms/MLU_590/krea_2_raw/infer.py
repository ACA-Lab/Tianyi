"""Generate an image with Krea 2 Raw on MLU590."""

from pathlib import Path

from tianyi.models.krea2_native import load_base
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.krea2_turbo_pipeline import keep_rotary_on_cpu
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    set_precision()
    pipe = load_base(config)
    keep_rotary_on_cpu(pipe.transformer)
    pipe.enable_model_cpu_offload(gpu_id=0, device="mlu")
    return pipe


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/krea_2_raw/config.json"
    run_cli(load_pipeline, config, __doc__)
