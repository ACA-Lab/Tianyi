"""Animate a reference image with StableAnimator on Ascend."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from animation.modules import face_model
from animation.pipelines import inference_pipeline_animation
from diffusers.models.attention_processor import AttnProcessor2_0
from huggingface_hub import hf_hub_download

from tianyi.models.stable_animator import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def noise(shape, *, generator, device, dtype):
    # The 512 × 512 reference consumes one Philox block before the video latent.
    return sfu_noise(
        shape,
        generator=generator,
        device=device,
        dtype=dtype,
        counter=1 if len(shape) == 5 else 0,
    )


def face_cache(folder):
    checkpoints = folder / "checkpoints"
    checkpoints.mkdir()
    for name in ("detection_Resnet50_Final.pth", "parsing_parsenet.pth"):
        source = hf_hub_download(
            "Skywork/SkyReels-A1",
            f"eval/face_encoder/{name}",
            revision="6cee256d5ea38dbbe87ff026566c95b6401d3124",
        )
        (checkpoints / name).symlink_to(source)
    bisenet = hf_hub_download(
        "leonelhs/facexlib",
        "parsing_bisenet.pth",
        revision="d3ad6bbf8333a8f4286c9cdd71b12dc7cd66fd8a",
    )
    (checkpoints / "parsing_bisenet.pth").symlink_to(bisenet)
    return folder


@torch.inference_mode()
def main():
    use_fp32()
    with (
        TemporaryDirectory() as folder,
        patch.object(face_model, "get_dir", partial(face_cache, Path(folder))),
        patch.object(inference_pipeline_animation, "randn_tensor", noise),
        patch.object(infer, "XFormersAttnProcessor", AttnProcessor2_0),
    ):
        infer.main(device="npu:0")


if __name__ == "__main__":
    main()
