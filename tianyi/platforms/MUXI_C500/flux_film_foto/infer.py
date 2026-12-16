"""Generate film-style photos with FLUX Film Foto on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import peft.tuners.lora.model as lora
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.flux_film_foto import infer
from tianyi.models.text_to_image import run_cli

from .noise import film_noise


def start_residual(module, args, kwargs):
    kwargs["hidden_states"] = kwargs["hidden_states"].float()
    kwargs["encoder_hidden_states"] = kwargs["encoder_hidden_states"].float()
    return args, kwargs


def norm_input(module, args):
    return (args[0].bfloat16(), *args[1:])


def end_residual(module, args, output):
    return tuple(state.bfloat16() for state in output)


def accumulate_residuals(blocks, norm_names):
    # Carry residuals in FP32 within each stack. The projections still use BF16.
    blocks[0].register_forward_pre_hook(start_residual, with_kwargs=True)
    for block in blocks:
        for name in norm_names:
            getattr(block, name).register_forward_pre_hook(norm_input)
    blocks[-1].register_forward_hook(end_residual)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    accumulate_residuals(
        pipe.transformer.transformer_blocks,
        ("norm1", "norm2", "norm1_context", "norm2_context"),
    )
    accumulate_residuals(pipe.transformer.single_transformer_blocks, ("norm",))
    return pipe


if __name__ == "__main__":
    # Use dense BF16 LoRA layers without the CUDA bitsandbytes extension.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    with patch.object(pipeline_flux, "randn_tensor", film_noise):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
