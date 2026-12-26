"""Load Z-Image-Turbo GGUF weights into the MLU590 pipeline."""

import torch
from diffusers import GGUFQuantizationConfig, ZImagePipeline, ZImageTransformer2DModel
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.platforms.MLU_590.gguf_weights import materialize_linears
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.z_image_rope import install as install_rotary


def load_pipeline(config):
    torch.set_num_threads(8)
    set_precision()
    install_rotary()
    base = snapshot_download(**config["checkpoint"])
    transformer = ZImageTransformer2DModel.from_single_file(
        hf_hub_download(**config["gguf"]),
        config=base,
        subfolder="transformer",
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    materialize_linears(transformer)
    pipe = ZImagePipeline.from_pretrained(
        base,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
        local_files_only=True,
    )
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe
