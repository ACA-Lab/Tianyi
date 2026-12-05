"""Transfer the pose from the second reference onto the first on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli


def place_pipeline(pipe):
    from accelerate import dispatch_model

    first = "mlu:0"
    second = "mlu:1"
    devices = dict.fromkeys(
        ("pos_embed", "time_text_embed", "txt_norm", "img_in", "txt_in"), first
    )
    devices.update(
        {
            f"transformer_blocks.{index}": first if index < 26 else second
            for index in range(60)
        }
    )
    devices.update(norm_out=second, proj_out=second)
    pipe.transformer = dispatch_model(
        pipe.transformer, device_map=devices, main_device=first
    )
    pipe.text_encoder.to(first)
    pipe.vae.to(first)
    return pipe


def main():
    for backend in ("transformer_engine", "xformers"):
        sys.modules[backend] = None
    import torch
    import torch_mlu  # noqa: F401

    from tianyi.models.anypose.infer import load_pipeline
    from tianyi.models.qwen_edit_lora import edit_rgb_pair

    torch.mlu.set_device(0)
    model = Path(__file__).resolve().parents[3] / "models" / "anypose"
    run_cli(
        partial(load_pipeline, place=place_pipeline),
        partial(edit_rgb_pair, generator_device="mlu:0"),
        model / "config.json",
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()
