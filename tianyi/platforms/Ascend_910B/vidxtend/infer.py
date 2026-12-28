"""Continue eight context frames on Ascend 910B."""

from itertools import count
from unittest.mock import patch

from diffusers.models.autoencoders import vae
from diffusers.schedulers import scheduling_ddim
from vidxtend import VidXTendPipeline
from vidxtend.pipelines import pipeline_vidxtend

from tianyi.models.vidxtend import infer
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


class AscendVidXTend(VidXTendPipeline):
    def __call__(self, *, generator, num_inference_steps, **kwargs):
        seed = generator.initial_seed()
        offsets = count()
        denoiser = Philox(seed, num_inference_steps + 1)

        # VAE samples use the default generator. The initial latent and DDIM
        # share a separate generator with the same seed.
        def posterior(shape, *, device, dtype, **kwargs):
            draw = Philox(seed, 1, offset=next(offsets))
            return draw.draw((1, *shape), device=device, dtype=dtype)[0]

        with (
            patch.object(vae, "randn_tensor", posterior),
            patch.object(pipeline_vidxtend, "randn_tensor", denoiser.draw),
            patch.object(scheduling_ddim, "randn_tensor", denoiser.draw),
        ):
            return super().__call__(
                generator=generator, num_inference_steps=num_inference_steps, **kwargs
            )


def load_pipeline(*, device):
    use_fp32()
    return infer.load_pipeline(
        device=device, pipeline_class=AscendVidXTend, offload=False
    )


if __name__ == "__main__":
    infer.main(device="npu:0", loader=load_pipeline)
