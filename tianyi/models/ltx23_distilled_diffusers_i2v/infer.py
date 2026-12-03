"""Generate video from a single reference frame with LTX-2.3 Distilled."""

from pathlib import Path

import torch
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import (
    LTX2ConditionPipeline,
    LTX2VideoCondition,
)
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli, write_rounded_video


def load_pipeline(config):
    return LTX2ConditionPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )


def first_frame(image, sampling):
    return {"conditions": [LTX2VideoCondition(frames=image, index=0, strength=1.0)]}


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        image_conditioned=True,
        prepare_condition=first_frame,
        save_video=write_rounded_video,
    )
