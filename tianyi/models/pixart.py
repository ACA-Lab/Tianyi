"""Load the PixArt pipeline and scheduler selected for a text-to-image run."""

import torch
from huggingface_hub import snapshot_download

from tianyi.models.autoencoder import Float32Decoder


def load_pipeline(
    config, *, pipeline_class, scheduler_class, device="cuda:0", upcast_vae=False
):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    options = {
        "torch_dtype": torch.float16,
        "use_safetensors": True,
        "local_files_only": True,
    }
    components = {}
    if upcast_vae:
        vae = Float32Decoder.from_pretrained(snapshot, subfolder="vae", **options)
        components["vae"] = vae.float()
    pipe = pipeline_class.from_pretrained(snapshot, **components, **options)
    pipe.scheduler = scheduler_class.from_config(config["scheduler"])
    return pipe.to(device)
