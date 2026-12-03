"""Generate images with OOO Anima using the native ComfyUI model and sampler."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.comfy_anima import generate
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    import comfy.sd
    import folder_paths
    from nodes import CLIPLoader, VAELoader

    torch.set_num_threads(8)
    model = hf_hub_download(**config["model"])
    encoder = Path(hf_hub_download(**config["text_encoder"]))
    vae_file = Path(hf_hub_download(**config["vae"]))
    folder_paths.add_model_folder_path("text_encoders", str(encoder.parent))
    folder_paths.add_model_folder_path("vae", str(vae_file.parent))

    diffusion = comfy.sd.load_diffusion_model(
        model, model_options={"dtype": torch.bfloat16}, disable_dynamic=True
    )
    (clip,) = CLIPLoader().load_clip(encoder.name, "stable_diffusion", "default")
    (vae,) = VAELoader().load_vae(vae_file.name)
    return diffusion, clip, vae


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
