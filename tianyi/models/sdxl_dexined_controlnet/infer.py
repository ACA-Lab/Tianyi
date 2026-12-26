"""Generate with SargeZT's SDXL ControlNet using a DexiNed soft-edge map."""

from pathlib import Path
from tempfile import TemporaryDirectory

from diffusers import EulerAncestralDiscreteScheduler
from huggingface_hub import hf_hub_download

from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_base import download_base
from tianyi.models.sdxl_controlnet import generate_from_map, load_pipeline


def load_controlnet(config, *, device="cuda:0"):
    source = config["checkpoint"]
    weight = hf_hub_download(**source)
    architecture = hf_hub_download(
        repo_id=source["repo_id"], revision=source["revision"], filename="config.json"
    )
    base = {
        "pretrained_model_name_or_path": download_base(),
        "local_files_only": True,
        "add_watermarker": False,
    }
    with TemporaryDirectory() as directory:
        checkpoint = Path(directory)
        # Diffusers expects its standard filename for the published weights.
        (checkpoint / "diffusion_pytorch_model.safetensors").symlink_to(weight)
        (checkpoint / "config.json").symlink_to(architecture)
        controlnet = {
            "pretrained_model_name_or_path": checkpoint,
            "local_files_only": True,
        }
        pipe = load_pipeline({"base": base, "controlnet": controlnet}, device=device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_controlnet,
        generate_from_map,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
