"""Generate an image from a prompt and style reference on MLU590."""

import json
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.krea2_style_reference.infer import generate, load_pipeline
from tianyi.models.modelscope_files import download_files
from tianyi.platforms.MLU_590.precision import set_precision

ROOT = Path(__file__).resolve().parent
MODEL_CONFIG = ROOT.parents[2] / "models/krea2_style_reference/config.json"


def load_mlu_pipeline(config):
    options = json.loads((ROOT / "config.json").read_text())
    base = download_files(options["repo_id"], options["revision"], options["files"])
    set_precision()
    return load_pipeline(
        config,
        base=base,
        pipeline_source="/opt/tianyi/krea2-style/pipeline.py",
        device="mlu:0",
    )


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, generate, MODEL_CONFIG, __doc__)
