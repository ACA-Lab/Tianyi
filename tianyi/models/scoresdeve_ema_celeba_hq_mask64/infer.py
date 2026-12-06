from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.models.unconditional_ddpm import run_cli


def load_component(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pipeline(repo, revision, *, dtype, device):
    root = Path(
        snapshot_download(
            repo,
            revision=revision,
            allow_patterns=[
                "pipeline.py",
                "scheduler/sde_ve_scheduler.py",
                "scheduler/scheduler_config.json",
                "unet/unet_model.py",
                "unet/config.json",
                "unet/diffusion_pytorch_model.safetensors",
            ],
        )
    )
    unet_class = load_component(root / "unet/unet_model.py").UNet2DModel
    scheduler_class = load_component(
        root / "scheduler/sde_ve_scheduler.py"
    ).ScoreSdeVeScheduler
    pipeline_class = load_component(root / "pipeline.py").ScoreSdeVePipeline
    unet = unet_class.from_pretrained(
        root / "unet", torch_dtype=dtype, local_files_only=True
    ).to(device)
    scheduler = scheduler_class.from_pretrained(
        root / "scheduler", local_files_only=True
    )
    pipeline = pipeline_class(unet=unet, scheduler=scheduler).to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def validate_image(image):
    if image.size != (64, 64):
        raise ValueError("Expected a 64×64 CelebA-HQ sample")


@torch.inference_mode()
def main(device="cuda"):
    run_cli(
        Path(__file__).with_name("config.json"),
        device=device,
        load_pipeline=load_pipeline,
        validate_image=validate_image,
    )


if __name__ == "__main__":
    main()
