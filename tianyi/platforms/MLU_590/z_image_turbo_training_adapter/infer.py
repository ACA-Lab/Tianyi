"""Generate images with Z-Image-Turbo training adapter v2 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/z_image_turbo_training_adapter/config.json"
)


def load_pipeline(config):
    for module in (
        "flash_attn",
        "triton",
        "xformers",
        "deepspeed",
        "transformer_engine",
    ):
        sys.modules[module] = None

    import torch
    import torch_mlu  # noqa: F401
    from diffusers.utils import import_utils

    import_utils._flash_attn_available = False
    import_utils._flash_attn_3_available = False

    import peft.tuners.lora.model as lora
    from diffusers import ZImagePipeline
    from huggingface_hub import hf_hub_download, snapshot_download

    from tianyi.platforms.MLU_590.z_image_rope import install_complex_cpu

    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    torch.set_num_threads(4)
    install_complex_cpu()
    pipe = ZImagePipeline.from_pretrained(
        snapshot_download(**config["base"]),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    adapter = hf_hub_download(**config["adapter"])
    pipe.load_lora_weights(adapter, adapter_name="dedistill_v2")
    pipe.set_adapters(["dedistill_v2"], adapter_weights=[1.0])
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
