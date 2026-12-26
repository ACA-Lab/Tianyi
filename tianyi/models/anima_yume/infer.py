"""Generate images with AnimaYume v0.2 using its native ComfyUI pipeline."""

from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.comfy_anima import generate
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    import folder_paths
    from nodes import CLIPLoader, UNETLoader, VAELoader

    files = {}
    for category, filename in config["weights"].items():
        path = Path(hf_hub_download(**config["model"], filename=filename))
        folder_paths.add_model_folder_path(category, str(path.parent))
        files[category] = path.name
    (diffusion,) = UNETLoader().load_unet(files["diffusion_models"], "default")
    (clip,) = CLIPLoader().load_clip(
        files["text_encoders"], "stable_diffusion", "default"
    )
    (vae,) = VAELoader().load_vae(files["vae"])
    return diffusion, clip, vae


def main():
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
