"""Generate identity-conditioned portraits with PhotoMaker V1 on MLU590."""

from pathlib import Path
from unittest.mock import patch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_precision import project
from tianyi.platforms.MLU_590.timestep_embedding import use_timestep_embedding

CONFIG = Path(__file__).resolve().parents[3] / "models/photomaker_v1/config.json"


def split_projection(layer, width, rows):
    # PhotoMaker fuses the adapter before inference. Split the merged weight.
    if hasattr(layer, "get_base_layer"):
        layer = layer.get_base_layer()
    forward = layer.forward

    def apply(value):
        if value.numel() // value.shape[-1] != rows:
            return forward(value)
        return project(layer, width, value, contiguous=False)

    layer.forward = apply


def load_pipeline(config):
    import peft.tuners.lora.model as lora
    import torch

    from tianyi.models.photomaker_sdxl import load_pipeline as load_sdxl

    torch.set_num_threads(4)
    with (
        patch.object(lora, "is_bnb_available", return_value=False),
        patch.object(lora, "is_bnb_4bit_available", return_value=False),
    ):
        pipe = load_sdxl(config["adapter"], "v1", device="mlu:0")

    for block in pipe.text_encoder.text_model.encoder.layers:
        attention = block.self_attn
        for layer in (
            attention.q_proj,
            attention.k_proj,
            attention.v_proj,
            attention.out_proj,
        ):
            split_projection(layer, 256, 77)
        split_projection(block.mlp.fc2, 448, 77)
    for block in pipe.text_encoder_2.text_model.encoder.layers:
        split_projection(block.mlp.fc2, 1728, 77)

    unet = pipe.unet
    use_timestep_embedding(unet.time_proj)
    use_timestep_embedding(unet.add_time_proj)
    split_projection(unet.time_embedding.linear_1, 128, 2)
    for name, layer in unet.named_modules():
        if name.endswith((".attn2.to_k", ".attn2.to_v")) and (
            layer.in_features,
            layer.out_features,
        ) == (2048, 640):
            split_projection(layer, 320, 154)
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.photomaker_v1.infer import generate

    run_cli(load_pipeline, generate, CONFIG, __doc__)
