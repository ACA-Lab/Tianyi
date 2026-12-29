"""Load Hunyuan3D flow matching on Ascend with a CPU noise generator."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch

from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


class ShapePipelineMixin:
    """Draw the seed-based latents used by the single-view 2.0 and 2.1 models."""

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return super().from_pretrained(path, device="npu:0", **kwargs)

    def prepare_latents(self, batch_size, dtype, device, generator, latents=None):
        if latents is None and generator is None:
            # The A100 pipeline draws one Philox block from the model seed.
            shape = (batch_size, *self.vae.latent_shape)
            noise = normal_block(torch.initial_seed(), shape, 0)
            latents = torch.from_numpy(noise).to(dtype)
        return super().prepare_latents(batch_size, dtype, device, generator, latents)


@contextmanager
def npu_pipeline():
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    use_fp32()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline
    load = partial(pipeline.from_pretrained, device="npu:0")
    with cpu_generator(), patch.object(pipeline, "from_pretrained", load):
        yield
