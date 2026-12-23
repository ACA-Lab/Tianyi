"""Run the SvenN SDXL Emoji adapter on MetaX C500."""

from pathlib import Path

import torch
from diffusers.utils import convert_unet_state_dict_to_peft
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.diffusion_lora import _load_base
from tianyi.models.text_to_image import run_cli


def load_emoji_pipeline(config, device):
    pipe, _ = _load_base(config)
    adapter = load_file(hf_hub_download(**config["lora"]))
    # The published weights use the original UNet attention processor keys.
    state = convert_unet_state_dict_to_peft(adapter)
    pipe.load_lora_weights(
        {f"unet.{key}": value for key, value in state.items()}, adapter_name="emoji"
    )
    pipe.set_adapters("emoji", adapter_weights=config["lora_scale"])
    return pipe.to(device)


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return load_emoji_pipeline(config, "cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
