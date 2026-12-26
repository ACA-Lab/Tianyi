"""Transfer a skeleton pose to an identity reference on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    from peft.tuners.lora import model as lora

    from tianyi.models.flux2_klein.model import load_pipeline as load_klein
    from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    use_cpu_positions()

    adapter = dict(config["lora"], adapter_name="indexed", weight=1.0)
    return load_klein(dict(config, lora=adapter), cpu_threads=4, offload_device="mlu:0")


def main():
    sys.modules["transformer_engine"] = None

    from tianyi.models.flux2_klein.model import edit_pair

    config = (
        Path(__file__).resolve().parents[3] / "models/klein_refcontrol_pose/config.json"
    )
    run_cli(
        load_pipeline,
        partial(edit_pair, size=(512, 768)),
        config,
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()
