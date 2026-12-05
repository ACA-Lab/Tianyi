"""Edit an RGB reference with the four-step BF16 Lightning adapter."""

from pathlib import Path

from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511, _load_adapter, _load_base
from tianyi.models.qwen_image_edit_2511.infer import edit


def load_pipeline(config, *, device=None):
    pipe = _load_base(QwenImageEditPlusPipeline, EDIT_2511)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"])
    _load_adapter(pipe, config["lora"], "lightning")
    pipe.set_adapters(["lightning"], adapter_weights=[1.0])
    pipe.enable_sequential_cpu_offload(device=device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
