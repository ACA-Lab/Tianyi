"""Reconstruct an untextured Hunyuan3D-2 mesh on Ascend 910B."""

import torch
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.models.hunyuan3d_2_shape import infer
from tianyi.models.hunyuan_shape import run
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


class ShapePipeline(Hunyuan3DDiTFlowMatchingPipeline):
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


def load_model():
    use_fp32()
    return infer.load_model(ShapePipeline)


if __name__ == "__main__":
    run(load_model)
