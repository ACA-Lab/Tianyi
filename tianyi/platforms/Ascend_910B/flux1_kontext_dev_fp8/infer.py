"""Edit images with the FLUX.1 Kontext FP8 checkpoint on Ascend 910B."""

from functools import partial

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.comfy_flux import configure_comfy, sampler_noise
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model(checkpoint, *, model_options):
    import comfy.sd
    import comfy.utils

    state, metadata = comfy.utils.load_torch_file(checkpoint, return_metadata=True)
    for key, tensor in state.items():
        state[key] = tensor.bfloat16()
    return comfy.sd.load_diffusion_model_state_dict(
        state,
        model_options={**model_options, "dtype": torch.bfloat16},
        metadata=metadata,
    )


def main():
    use_fp32()
    configure_comfy()
    from tianyi.models.flux1_kontext_dev_fp8 import infer

    with sampler_noise():
        run_cli(
            partial(infer.load_pipeline, load_model=load_model),
            infer.edit,
            infer.CONFIG,
            __doc__,
        )


if __name__ == "__main__":
    main()
