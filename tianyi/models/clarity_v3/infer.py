"""Generate images with Clarity v3 and the recommended SD VAE."""

from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.stable_diffusion import load_sd15_single_file, sd15_config_directory
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    vae = Float32Decoder.from_single_file(
        hf_hub_download(**config["vae"]),
        config=sd15_config_directory(),
        subfolder="vae",
        local_files_only=True,
    )
    vae.register_to_config(force_upcast=False)
    return load_sd15_single_file(config, vae=vae, upcast_vae=False, device=device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
