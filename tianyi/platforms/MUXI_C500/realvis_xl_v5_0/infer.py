"""Generate images with RealVisXL v5.0 using DPM++ 2M Karras."""

import json
from pathlib import Path

from tianyi.models.realvis_xl_v5_0 import infer
from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.models.text_to_image import run_cli


def load_realvis(settings):
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    return load_pipeline({**config, **settings})


if __name__ == "__main__":
    run_cli(load_realvis, Path(__file__).with_name("config.json"), __doc__)
