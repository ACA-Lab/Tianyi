"""Run the official ImgEdit Judge with Cambricon FlashAttention."""

import argparse
import os
import sys
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

from ._judge import judge


def move_rotary_buffers(model):
    for module in model.modules():
        if "inv_freq" in module._non_persistent_buffers_set:
            module.inv_freq = module.inv_freq.to(model.device)
            if hasattr(module, "original_inv_freq"):
                module.original_inv_freq = module.inv_freq


def load_slow_image_processor(base, **kwargs):
    from transformers import AutoProcessor, Qwen2VLImageProcessor

    # Setting use_fast=False on AutoProcessor also switches the tokenizer.
    processor = AutoProcessor.from_pretrained(base, **kwargs)
    processor.image_processor = Qwen2VLImageProcessor.from_pretrained(
        base, use_fast=False, **kwargs
    )
    return processor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument("--slow-processor", action="store_true")
    speed.add_argument("--slow-image-processor", action="store_true")
    parser.add_argument("--host-vision", action="store_true")
    args = parser.parse_args()
    output = Path("/outputs")
    slow = os.environ.get("TIANYI_IMGEDIT_SLOW") == "1"
    processor_options = {"use_fast": False} if slow or args.slow_processor else None
    if os.environ.get("TIANYI_IMGEDIT_451") == "1":
        for backend in ("deepspeed", "transformer_engine"):
            sys.modules[backend] = None
    if os.environ.get("TIANYI_IMGEDIT_456") == "1":
        for backend in ("deepspeed", "transformer_engine", "xformers"):
            sys.modules[backend] = None
    if args.host_vision:
        from ._vision_MLU590 import install

        def prepare(model):
            move_rotary_buffers(model)
            install(model)

        set_precision()
        judge(output, prepare_model=prepare, processor_options=processor_options)
        return

    loader = load_slow_image_processor if args.slow_image_processor else None
    if os.environ.get("TIANYI_IMGEDIT_STOCK") == "1":
        if os.environ.get("TIANYI_IMGEDIT_PRECISION") == "1":
            set_precision()
        judge(output, processor_options=processor_options, processor_loader=loader)
        return

    if os.environ.get("TIANYI_IMGEDIT_SDPA") == "1":
        set_precision()
        judge(
            output,
            processor_options=processor_options,
            attention="sdpa",
            device_map={"": "mlu:0"},
        )
        return

    if slow or os.environ.get("TIANYI_IMGEDIT_NATIVE") == "1":
        for backend in ("deepspeed", "transformer_engine", "xformers"):
            sys.modules[backend] = None
        from triton.runtime.driver import driver

        from ._rotary_MLU590 import install

        set_precision()
        install()
        driver.active.get_current_device()
        judge(output, processor_options=processor_options)
        return

    if os.environ.get("TIANYI_IMGEDIT_FAST") != "1":
        set_precision()
    judge(
        output,
        prepare_model=move_rotary_buffers,
        processor_options=processor_options,
        processor_loader=loader,
    )


if __name__ == "__main__":
    main()
