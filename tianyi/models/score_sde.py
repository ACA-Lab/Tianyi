from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from huggingface_hub import snapshot_download


def load_source(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pipeline(repo_id, revision, device):
    root = Path(
        snapshot_download(
            repo_id,
            revision=revision,
            allow_patterns=["pipeline.py", "unet/*", "scheduler/*"],
        )
    )
    unet_module = load_source(root / "unet/unet_model.py")
    scheduler_module = load_source(root / "scheduler/sde_ve_scheduler.py")
    pipeline_module = load_source(root / "pipeline.py")
    unet = unet_module.UNet2DModel.from_pretrained(
        root / "unet", torch_dtype=torch.float32, local_files_only=True
    ).to(device)
    scheduler = scheduler_module.ScoreSdeVeScheduler.from_pretrained(
        root / "scheduler", local_files_only=True
    )
    return pipeline_module.ScoreSdeVePipeline(unet=unet, scheduler=scheduler).to(device)
