"""Run InfiniteYou AES Stage 2 on one MLU590."""

from functools import wraps
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.infiniteyou.face import FaceSession
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def aligned_draws(forward):
    @wraps(forward)
    def generate(*args, **kwargs):
        randn = torch.randn
        offset = 0

        def draw(*shape, **options):
            nonlocal offset
            native = randn(*shape, **options)
            if native.device.type != "mlu" or tuple(native.shape) != (1, 16, 144, 108):
                return native
            # The control VAE and FLUX consume consecutive draws from the global seed.
            values, offset = normal_noise(
                torch.mlu.initial_seed(), native.numel(), offset
            )
            return (
                torch.from_numpy(values + 0.0)
                .reshape_as(native)
                .to(torch.bfloat16)
                .to(native.device)
            )

        with patch.object(torch, "randn", draw):
            image = forward(*args, **kwargs)
        if offset != 8:
            raise RuntimeError("Expected one VAE draw and one FLUX latent draw")
        return image

    return generate


def main():
    prepare_runtime()
    from insightface.model_zoo import model_zoo
    from pipelines.pipeline_infu_flux import InfUFluxPipeline

    from tianyi.models.infiniteyou.infer import main as run

    with (
        patch.object(model_zoo, "PickableInferenceSession", FaceSession),
        patch.object(
            InfUFluxPipeline, "__call__", aligned_draws(InfUFluxPipeline.__call__)
        ),
    ):
        run()


if __name__ == "__main__":
    main()
