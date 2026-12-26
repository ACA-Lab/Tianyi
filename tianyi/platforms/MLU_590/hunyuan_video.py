"""Verify the published native HunyuanVideo checkpoints before loading them."""

import os
import sys
from functools import partial
from hashlib import file_digest

import torch

from tianyi.models.hunyuan_native import generate_lora_clips
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.video_patch import initial_noise


def enable_checkpoint_loading(checkpoints):
    for path, expected in checkpoints.items():
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(
                f"Unexpected HunyuanVideo checkpoint contents: {path.name}"
            )
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"


def prepare_lora(adapter_sha, base, adapter):
    model = base / "hunyuan-video-t2v-720p"
    enable_checkpoint_loading(
        {
            adapter: adapter_sha,
            model
            / "transformers/mp_rank_00_model_states.pt": "00f4be6dcdc12c9f9a0a412a1000a4ace857c384f2834e6a23b78e3e5d7cac6a",
            model
            / "vae/pytorch_model.pt": "95d1fc707c1421ccd88ea542838ab4c5d45a5babb48205bac9ce0985525f9818",
        }
    )
    set_precision()


def run_lora(config, description, fuse, adapter_sha):
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None

    def configure(transformer, adapter):
        # Import after the native sampler resolves its checkpoint paths.
        from hyvideo.diffusion.pipelines import pipeline_hunyuan_video

        pipeline_hunyuan_video.randn_tensor = initial_noise
        fuse(transformer, adapter)

    generate_lora_clips(
        config,
        description,
        configure,
        device=torch.device("mlu:0"),
        prepare=partial(prepare_lora, adapter_sha),
    )
