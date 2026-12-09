"""Edit an RGB material reference with the white-film and Lightning adapters."""

from pathlib import Path

from diffusers import QwenImageEditPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import (
    EDIT,
    LIGHTNING,
    _load_adapter,
    _load_base,
    edit_contained,
)


def load_pipeline(config, *, offload_device=None):
    pipe = _load_base(QwenImageEditPipeline, EDIT)
    _load_adapter(pipe, config["lora"], "white_to_material")
    _load_adapter(pipe, LIGHTNING, "lightning_v11")
    pipe.set_adapters(
        ["white_to_material", "lightning_v11"], adapter_weights=[1.0, 1.0]
    )
    kwargs = {} if offload_device is None else {"device": offload_device}
    pipe.enable_sequential_cpu_offload(**kwargs)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline, edit_contained, Path(__file__).with_name("config.json"), __doc__
    )
