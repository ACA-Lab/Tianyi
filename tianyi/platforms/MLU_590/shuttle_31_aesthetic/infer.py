"""Generate images with Shuttle 3.1 Aesthetic on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/shuttle_31_aesthetic/config.json"


def load_pipeline(config):
    prepare_runtime()
    import torch
    from diffusers import FluxPipeline
    from huggingface_hub import snapshot_download

    source = snapshot_download(**config["checkpoint"])
    pipe = FluxPipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
