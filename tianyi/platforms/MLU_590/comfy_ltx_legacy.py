"""Run the original LTXV 0.9 and 0.9.5 workflows on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare_server(work, config):
    os.environ["TORCH_ALLOW_TF32_CNNL_OVERRIDE"] = "0"
    os.environ["TIANYI_MLU_LTX_LEGACY_VAE"] = "1"
    config["server_args"].extend(("--disable-dynamic-vram", "--highvram"))
    prepare_gguf_server(work, config)


def generate(model_name, description):
    models = Path(__file__).resolve().parents[2] / "models"
    run_image_workflow(
        models / model_name,
        description,
        image_node="78",
        prompt_node="6",
        seed_nodes=("72",),
        save_node="41",
        prepare_adapter=prepare_server,
        encode=encode_webp,
        server_module="tianyi.platforms.MLU_590.comfy_ltx_legacy",
    )


def prepare_ltx():
    import torch
    from comfy import model_management
    from comfy.ldm.lightricks import model

    model_management.text_encoder_offload_device = model_management.get_torch_device
    model_management.vae_offload_device = model_management.get_torch_device
    original_grid = model.generate_freq_grid_pytorch

    def frequency_grid(
        positional_embedding_theta,
        positional_embedding_max_pos_count,
        inner_dim,
        device,
    ):
        target = torch.device(device)
        grid_device = torch.device("cpu") if target.type == "mlu" else target
        return original_grid(
            positional_embedding_theta,
            positional_embedding_max_pos_count,
            inner_dim,
            grid_device,
        ).to(target)

    model.generate_freq_grid_pytorch = frequency_grid


if __name__ == "__main__":
    from tianyi.platforms.MLU_590.comfy_z_image_server import run

    run(prepare_ltx, convolution_tf32=False)
