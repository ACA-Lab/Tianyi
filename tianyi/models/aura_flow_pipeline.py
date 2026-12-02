"""Load AuraFlow in FP16 with the float32 VAE decode used by the A100 runs."""

import torch
from diffusers import AuraFlowPipeline
from huggingface_hub import snapshot_download

from tianyi.models.autoencoder import Float32Decoder


def load_components(config, pipeline_class=AuraFlowPipeline):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    vae = Float32Decoder.from_pretrained(
        snapshot, subfolder="vae", torch_dtype=torch.float16, local_files_only=True
    )
    pipe = pipeline_class.from_pretrained(
        snapshot,
        vae=vae,
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
    )
    pipe.vae.float()
    pipe.vae.register_to_config(force_upcast=False)
    return pipe
