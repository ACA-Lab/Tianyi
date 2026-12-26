"""Generate an image with the M3LT SDXL LoRA on MLU590."""

from functools import partial
from unittest.mock import patch

from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import run
from tianyi.platforms.MLU_590.sdxl_precision import encode_text, project


def load_pipeline(config):
    prepare_runtime()
    import peft.tuners.lora.model as lora

    from tianyi.models.sdxl_lora import load_pipeline as load_sdxl

    with (
        patch.object(lora, "is_bnb_available", return_value=False),
        patch.object(lora, "is_bnb_4bit_available", return_value=False),
    ):
        pipe = load_sdxl(config, device="mlu:0", safety_checker=None)

    use_centered_group_norm(pipe.unet)
    (adapter,) = pipe.get_active_adapters()
    for encoder in (pipe.text_encoder, pipe.text_encoder_2):
        encoder.forward = partial(encode_text, encoder.forward)
        for block in encoder.text_model.encoder.layers:
            attention = block.self_attn
            for layer in (
                attention.q_proj,
                attention.k_proj,
                attention.v_proj,
                attention.out_proj,
            ):
                # Only CLIP-L splits the base projection. Both encoders split LoRA A.
                if encoder is pipe.text_encoder:
                    base = layer.get_base_layer()
                    base.forward = partial(project, base, 256, contiguous=False)
                down = layer.lora_A[adapter]
                down.forward = partial(project, down, 128, contiguous=False)
    return pipe


if __name__ == "__main__":
    run("sdxl_m3lt", __doc__, loader=load_pipeline)
