"""Animate a portrait from positive and negative pose sequences on one C500."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import torch
from PIL import Image
from torch.distributed.utils import _cast_forward_inputs
from wan import WanI2VDancer
from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
from wan.distributed.xdit_context_parallel_dancer import usp_dit_forward
from wan.utils.utils import cache_video

from tianyi.models.steadydancer_14b.infer import checkpoint, load_poses
from tianyi.platforms.MUXI_C500.steadydancer_14b.projection import project_patches


def cast_inputs(module, args, kwargs):
    # A100 FSDP casts floating inputs once at the root of the denoiser.
    return _cast_forward_inputs(torch.bfloat16, *args, **kwargs)


def generate(samples, weights):
    config = WAN_CONFIGS["i2v-14B"]
    pipeline = WanI2VDancer(
        config=config,
        checkpoint_dir=str(weights),
        st_cond_cfg=0.1,
        end_cond_cfg=0.4,
    )
    pipeline.sp_size = 4
    model = pipeline.model
    model.forward = MethodType(usp_dit_forward, model)
    model.register_forward_pre_hook(cast_inputs, with_kwargs=True)
    for layer in (
        model.patch_embedding,
        model.patch_embedding_fuse,
        model.patch_embedding_ref_c,
    ):
        layer.forward = MethodType(project_patches, layer)

    for row in samples:
        with Image.open(row["image"]) as source:
            image = source.convert("RGB")
        positive = load_poses(row["positive"], image.size)
        negative = load_poses(row["negative"], image.size)
        video = pipeline.generate(
            row["prompt"],
            image,
            img_x=image.copy(),
            img_c=positive[0],
            condition=positive,
            condition_null=negative,
            max_area=MAX_AREA_CONFIGS["832*480"],
            frame_num=81,
            shift=3.0,
            sample_solver="unipc",
            sampling_steps=40,
            guide_scale=5.0,
            condition_guide_scale=1.0,
            seed=row["seed"],
            offload_model=False,
        )
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        cache_video(video[None], str(output), fps=config.sample_fps, nrow=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        weights = Path(directory)
        checkpoint(weights)
        generate(json.loads(args.manifest.read_text()), weights)


if __name__ == "__main__":
    main()
