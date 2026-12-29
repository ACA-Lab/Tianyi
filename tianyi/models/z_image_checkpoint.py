"""Load Z-Image checkpoints in BF16."""

import torch
from diffusers import GGUFQuantizationConfig, ZImagePipeline, ZImageTransformer2DModel
from huggingface_hub import hf_hub_download, snapshot_download


def load_checkpoint(config):
    base = snapshot_download(**config["checkpoint"])
    if "gguf" in config:
        transformer = ZImageTransformer2DModel.from_single_file(
            hf_hub_download(**config["gguf"]),
            config=base,
            subfolder="transformer",
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        pipe = ZImagePipeline.from_pretrained(
            base, transformer=transformer, dtype=torch.bfloat16, local_files_only=True
        )
    else:
        pipe = ZImagePipeline.from_pretrained(
            base,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
            local_files_only=True,
        )
    return pipe


def load_pipeline(config, *, cpu_offload=True, offload_device=None):
    pipe = load_checkpoint(config)
    if cpu_offload:
        options = {} if offload_device is None else {"device": offload_device}
        pipe.enable_model_cpu_offload(gpu_id=0, **options)
    else:
        pipe.to("cuda")
    return pipe
