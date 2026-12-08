"""Reconstruct a mesh from a foreground RGBA image on MetaX C500."""

import numpy as np
import torch
from triposg.pipelines.pipeline_triposg import TripoSGPipeline

from tianyi.models.triposg import infer as reference
from tianyi.platforms.MUXI_C500._philox import philox_words


class MetaXTripoSGPipeline(TripoSGPipeline):
    def prepare_latents(
        self,
        batch_size,
        num_tokens,
        num_channels_latents,
        dtype,
        device,
        generator,
        latents=None,
    ):
        offset = generator.get_offset() if latents is None else None
        native = super().prepare_latents(
            batch_size,
            num_tokens,
            num_channels_latents,
            dtype,
            device,
            generator,
            latents,
        )
        if latents is not None:
            return native

        # Keep the generator advance and reconstruct the A100 launch's initial draw.
        x, y = philox_words(generator.initial_seed(), offset, native.numel())
        scale = np.float32(2**-32)
        turn = np.float32(2 * np.pi * 2**-32)
        uniform = (x.astype(np.float64) * scale + scale / 2).astype(np.float32)
        angle = (y.astype(np.float64) * turn + turn / 2).astype(np.float32)
        noise = np.sqrt(np.float32(-2) * np.log(uniform)) * np.sin(angle)
        return torch.from_numpy(noise.reshape(native.shape)).to(
            device=device, dtype=dtype
        )


def reconstruct(images, output):
    reference.reconstruct(images, output, MetaXTripoSGPipeline)


if __name__ == "__main__":
    reference.main(reconstruct)
