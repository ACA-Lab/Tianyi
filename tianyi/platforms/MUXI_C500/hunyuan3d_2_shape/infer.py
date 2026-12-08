"""Reconstruct an untextured mesh with Hunyuan3D-2 on MetaX C500."""

import torch
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.models.hunyuan3d_2_shape import infer as reference
from tianyi.platforms.MUXI_C500._philox import fp16_normal


class MetaXShapePipeline(Hunyuan3DDiTFlowMatchingPipeline):
    def prepare_latents(self, batch_size, dtype, device, generator, latents=None):
        rng = generator or torch.cuda.default_generators[torch.cuda.current_device()]
        offset = rng.get_offset() if latents is None else None
        native = super().prepare_latents(batch_size, dtype, device, generator, latents)
        if latents is not None:
            return native
        # Advance the native stream once and reproduce the A100 Philox draw.
        noise = fp16_normal(rng.initial_seed(), offset, native.shape)
        return torch.from_numpy(noise).to(device=device, dtype=dtype)


def load_model():
    return reference.load_model(MetaXShapePipeline)


if __name__ == "__main__":
    reference.run(load_model)
