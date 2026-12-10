"""Start native LTXV with its verified MLU590 weight placement and FP32 grid."""

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare_ltx():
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
    run(prepare_ltx, convolution_tf32=False)
