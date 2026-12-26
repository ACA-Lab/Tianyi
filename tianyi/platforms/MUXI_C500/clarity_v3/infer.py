"""Generate images with Clarity v3 on MetaX C500."""

from pathlib import Path

from diffusers import PNDMScheduler
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.stable_diffusion import _load_embedded_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    base = snapshot_download(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        allow_patterns=[
            "model_index.json",
            "*/config.json",
            "scheduler/*.json",
            "tokenizer/*",
            "feature_extractor/*.json",
        ],
    )
    vae = Float32Decoder.from_single_file(
        hf_hub_download(**config["vae"]),
        config=base,
        subfolder="vae",
        local_files_only=True,
    )
    vae.register_to_config(force_upcast=False)
    return _load_embedded_pipeline(
        hf_hub_download(**config["checkpoint"]),
        base,
        PNDMScheduler.from_pretrained(base, subfolder="scheduler"),
        vae=vae,
        upcast_vae=False,
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
