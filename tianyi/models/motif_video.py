"""Load the native Motif video pipeline with its published transformer or GGUF weights."""

import torch
from diffusers import (
    GGUFQuantizationConfig,
    MotifVideoPipeline,
    MotifVideoTransformer3DModel,
)
from huggingface_hub import hf_hub_download, snapshot_download


def load_pipeline(config):
    base = snapshot_download(**config["base"])
    components = {}
    if "quantized" in config:
        gguf = hf_hub_download(**config["quantized"])
        components["transformer"] = MotifVideoTransformer3DModel.from_single_file(
            gguf,
            config=base,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            local_files_only=True,
        )
    return MotifVideoPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True, **components
    )
