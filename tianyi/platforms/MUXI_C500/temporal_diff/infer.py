"""Animate text prompts with TemporalDiff on MetaX C500."""

from functools import partial

import torch

from tianyi.models.temporal_diff.infer import main
from tianyi.platforms.MUXI_C500._philox import a100_fp16_normal4


def prepare_latents(
    prepare,
    batch_size,
    num_channels_latents,
    num_frames,
    height,
    width,
    dtype,
    device,
    generator,
    latents=None,
):
    offset = generator.get_offset()
    native = prepare(
        batch_size,
        num_channels_latents,
        num_frames,
        height,
        width,
        dtype,
        device,
        generator,
        latents,
    )
    if latents is not None:
        return native

    # Preserve the native generator advance and match the accepted A100 layout.
    noise = a100_fp16_normal4(
        generator.initial_seed(), offset, native.shape, fused_rounding=False
    )
    return torch.from_numpy(noise).to(native)


def configure(pipe):
    pipe.prepare_latents = partial(prepare_latents, pipe.prepare_latents)
    return pipe


if __name__ == "__main__":
    main(configure=configure)
