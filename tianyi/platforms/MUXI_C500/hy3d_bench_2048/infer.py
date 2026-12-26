"""Generate a mesh with the HY3D-Bench 2,048-token baseline on MetaX C500."""

import torch
from baselines.core.pipelines import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.models.hy3d_bench_2048 import infer as reference
from tianyi.platforms.MUXI_C500._philox import fp16_normal


class MetaXShapePipeline(Hunyuan3DDiTFlowMatchingPipeline):
    def prepare_latents(self, batch_size, dtype, device, generator, latents=None):
        if latents is not None:
            return super().prepare_latents(
                batch_size, dtype, device, generator, latents
            )
        rng = torch.cuda.default_generators[torch.cuda.current_device()]
        offset = rng.get_offset()
        native = super().prepare_latents(batch_size, dtype, device, generator)
        # Preserve the native stream advance and use the CUDA Philox first draw.
        noise = fp16_normal(
            rng.initial_seed(), offset, native.shape, fused_rounding=True
        )
        latents = torch.from_numpy(noise).to(device=device, dtype=dtype)
        return super().prepare_latents(batch_size, dtype, device, generator, latents)


def reconstruct(images, output):
    reference.reconstruct(
        images,
        output,
        "tianyi.platforms.MUXI_C500.hy3d_bench_2048.infer.MetaXShapePipeline",
    )


if __name__ == "__main__":
    reference.main(reconstruct)
