"""Generate images with the native OOO Anima sampler on MLU590."""

import sys
from pathlib import Path
from typing import List, get_args, get_origin, get_type_hints

import torch

from tianyi.models.comfy_anima import generate
from tianyi.models.ooo_anima.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_mlu_pipeline(config):
    from comfy.cli_args import args

    args.base_directory = "/outputs/.comfy"
    # Comfy Kitchen uses eager operators on MLU.
    sys.modules["triton"] = None
    infer_schema = torch.library.infer_schema

    def infer_list_schema(function, *, mutates_args, **kwargs):
        annotations = get_type_hints(function)
        for name, annotation in annotations.items():
            if get_origin(annotation) is list:
                (element,) = get_args(annotation)
                function.__annotations__[name] = List[element]
        return infer_schema(function, mutates_args=mutates_args, **kwargs)

    torch.library.infer_schema = infer_list_schema
    try:
        pipeline = load_pipeline(config)
    finally:
        torch.library.infer_schema = infer_schema
    torch.set_num_threads(4)
    return pipeline


def generate_mlu(*args, **kwargs):
    with torch.inference_mode():
        return generate(*args, **kwargs)


if __name__ == "__main__":
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/ooo_anima/config.json"
    run_cli(load_mlu_pipeline, config, __doc__, generate=generate_mlu)
