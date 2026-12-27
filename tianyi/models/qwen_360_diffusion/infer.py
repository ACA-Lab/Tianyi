"""Generate equirectangular images with the Qwen 360 Diffusion LoRA."""

from pathlib import Path

import torch
from diffusers import QwenImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import Qwen2_5_VLForConditionalGeneration

from tianyi.models.text_to_image import run_cli


class QwenPromptEncoder(Qwen2_5_VLForConditionalGeneration):
    """Use the hidden-state forward pass with the 4.51 prompt encoder configuration."""

    @classmethod
    def can_generate(cls):
        return False


def create_pipeline(config, *, pipeline_class=QwenImagePipeline):
    torch.set_num_threads(4)
    source = snapshot_download(**config["base"])
    encoder = QwenPromptEncoder.from_pretrained(
        source,
        subfolder="text_encoder",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe = pipeline_class.from_pretrained(
        source, text_encoder=encoder, torch_dtype=torch.bfloat16, local_files_only=True
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="qwen360"
    )
    pipe.set_adapters(["qwen360"], adapter_weights=[1.0])
    return pipe


def load_pipeline(config):
    pipe = create_pipeline(config)
    pipe.enable_sequential_cpu_offload()
    pipe.enable_vae_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
