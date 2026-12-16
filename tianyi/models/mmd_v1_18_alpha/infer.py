"""Generate with ShinCore's MMD V1-18 Model Merge Alpha checkpoint."""

from pathlib import Path

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download
from pytorch_lightning.callbacks import ModelCheckpoint

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def require_fp32_input(conv, backend):
    forward = conv.forward

    def project(x):
        previous = backend.allow_tf32
        backend.allow_tf32 = False
        try:
            return forward(x)
        finally:
            backend.allow_tf32 = previous

    conv.forward = project


def load_pipeline(config, device="cuda:0"):
    checkpoint = hf_hub_download(**config["checkpoint"])
    sd15 = download_files(**config["pipeline_config"])
    torch.set_num_threads(4)
    # The checkpoint's training metadata contains a Lightning callback and a NumPy float64 scalar.
    metadata_types = [
        ModelCheckpoint,
        np.core.multiarray.scalar,
        np.dtype,
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(metadata_types):
        pipe = StableDiffusionPipeline.from_single_file(
            checkpoint,
            config=str(sd15),
            torch_dtype=torch.float32,
            safety_checker=None,
            local_files_only=True,
        ).to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
    )
    # Keep the first UNet convolution in FP32 on both backends.
    backend = torch.backends.cudnn if device.startswith("cuda") else torch.backends.cnnl
    require_fp32_input(pipe.unet.conv_in, backend)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
