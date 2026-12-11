"""Run the Krea 2 ReID reference editor on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.krea2_turbo import download_turbo
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/krea2_reid/config.json"


def load(config):
    from peft.tuners.lora import model as lora_model

    from tianyi.models.krea2_edit import load_pipeline

    torch.mlu.set_device(0)
    torch.set_grad_enabled(False)
    set_precision()
    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    pipe = load_pipeline(config, device="mlu:0", base=download_turbo())
    processor = pipe.vl_processor.image_processor
    preprocess = processor.preprocess

    def preprocess_on_cpu(images, *args, **kwargs):
        if not isinstance(images, (list, tuple)):
            images = [images]
        references = [
            image.cpu()
            if isinstance(image, torch.Tensor) and image.device.type == "mlu"
            else image
            for image in images
        ]
        return preprocess(references, *args, **kwargs)

    processor.preprocess = preprocess_on_cpu
    return pipe


def main():
    for package in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[package] = None
    from tianyi.models.krea2_reid.infer import edit

    run_cli(load, edit, CONFIG, __doc__)


if __name__ == "__main__":
    main()
