"""Load the Wuli Qwen-Image-2512 adapters with sequential MLU offload."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.qwen_image_rope import install


@torch.no_grad()
def load_pipeline(config):
    import peft.tuners.lora.model as lora
    from diffusers import QwenImagePipeline
    from diffusers.models.transformers import transformer_qwenimage

    torch.set_num_threads(8)
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    install(transformer_qwenimage)

    base = download_files(**config["base"])
    pipe = QwenImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="turbo"
    )
    pipe.set_adapters(["turbo"], adapter_weights=[1.0])
    for component in (pipe.vae, pipe.text_encoder, pipe.transformer):
        for parameter in component.parameters():
            parameter.data = parameter.data.clone()
    pipe.enable_sequential_cpu_offload(gpu_id=0, device="mlu")
    return pipe


def run(model, description):
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(load_pipeline, config, description)
