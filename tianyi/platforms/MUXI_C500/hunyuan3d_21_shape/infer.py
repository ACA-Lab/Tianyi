"""Reconstruct an untextured mesh with Hunyuan3D-2.1 on MetaX C500."""

from pathlib import Path

import torch
from hy3dshape import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.models.hunyuan3d_21_shape import infer as reference
from tianyi.models.hunyuan_shape import ShapeGenerator, run
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


class MetaXShapePipeline(Hunyuan3DDiTFlowMatchingPipeline):
    def prepare_latents(self, batch_size, dtype, device, generator, latents=None):
        rng = generator or torch.cuda.default_generators[torch.cuda.current_device()]
        offset = rng.get_offset() if latents is None else None
        native = super().prepare_latents(batch_size, dtype, device, generator, latents)
        if latents is not None:
            return native
        # Keep the native generator advance and match A100 rounding for the first draw.
        noise = normal(rng.initial_seed(), native.numel(), start_offset=offset)
        return torch.from_numpy(noise.reshape(native.shape)).to(
            device=device, dtype=dtype
        )


def load_model():
    config = Path(reference.__file__).with_name("config.json")
    return ShapeGenerator(MetaXShapePipeline, config)


if __name__ == "__main__":
    run(load_model)
