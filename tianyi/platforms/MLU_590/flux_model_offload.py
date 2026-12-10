"""Load a FLUX.1 pipeline with native model CPU offload on MLU590."""

import torch

from tianyi.platforms.MLU_590.precision import set_precision


@torch.no_grad()
def prepare_native_pipeline(pipe):
    torch.set_num_threads(8)
    set_precision()
    for component in (
        pipe.text_encoder,
        pipe.text_encoder_2,
        pipe.transformer,
        pipe.vae,
    ):
        for parameter in component.parameters():
            parameter.data = parameter.data.clone()


def load_pipeline(config):
    import diffusers_mlu  # noqa: F401

    from tianyi.models.flux_checkpoint import load_pipeline as load_checkpoint

    torch.mlu.set_device(0)
    torch.set_num_threads(8)
    set_precision()
    return load_checkpoint(config, device="mlu:0")
