"""Load a BF16 FLUX adapter before attaching the model offload hooks."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.diffusion_lora import _load_base
from tianyi.models.text_to_image import generate_image


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe, _ = _load_base(config)
    adapter = Path(hf_hub_download(**config["lora"]))
    if name := config.get("adapter_name"):
        pipe.load_lora_weights(
            str(adapter.parent), weight_name=adapter.name, adapter_name=name
        )
        pipe.set_adapters([name], adapter_weights=[config["adapter_scale"]])
    else:
        pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipe.enable_model_cpu_offload(gpu_id=0, device="cuda")
    return pipe


def generate(pipe, prompt, *, prompt_suffix, **sampling):
    return generate_image(pipe, prompt + prompt_suffix, **sampling)
