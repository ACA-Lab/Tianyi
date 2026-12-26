"""Generate images with Qwen-Image and the Anime IRL LoRA on two A100s."""

from pathlib import Path

import torch
from accelerate import dispatch_model
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import QwenImagePipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


class TwoGPUQwenImage(QwenImagePipeline):
    @property
    def _execution_device(self):
        return torch.device("cuda:0")


def create_pipeline(config, pipeline_class):
    torch.set_num_threads(4)
    pipe = pipeline_class.from_pretrained(
        download_files(**config["base"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    weight = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(weight.parent), weight_name=weight.name, adapter_name="anime_irl"
    )
    pipe.set_adapters(["anime_irl"], adapter_weights=[1.0])

    return pipe


def load_pipeline(config):
    pipe = create_pipeline(config, TwoGPUQwenImage)
    pipe.text_encoder.to("cuda:1")
    add_hook_to_module(
        pipe.text_encoder,
        AlignDevicesHook(execution_device="cuda:1", io_same_device=True),
    )
    pipe.vae.to("cuda:0")
    pipe.transformer = dispatch_model(
        pipe.transformer,
        device_map=config["transformer_device_map"],
        main_device="cuda:0",
        force_hooks=True,
    )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
