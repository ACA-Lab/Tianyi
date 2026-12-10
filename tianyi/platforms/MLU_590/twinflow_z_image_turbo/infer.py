"""Generate images with TwinFlow Z-Image-Turbo on MLU590."""

from pathlib import Path


def main():
    import diffusers
    import torch
    from diffusers.models.transformers import transformer_z_image

    from tianyi.platforms.MLU_590.twinflow_runtime import (
        load_module,
        sampling_loop,
    )
    from tianyi.platforms.MLU_590.z_image_rope import install

    legacy = load_module("base_z_image.py", "diffusers.models.transformers")
    install(module=legacy)
    diffusers.ZImageTransformer2DModel = legacy.ZImageTransformer2DModel
    transformer_z_image.TimestepEmbedder = legacy.TimestepEmbedder

    from diffusers_patch.z_image.modeling_z_image import ZImage

    from tianyi.models.twinflow import run

    def load(snapshot):
        device = torch.device("mlu:0")
        model = ZImage(str(snapshot), aux_time_embed=True, device=device)
        model.transformer.to(device)
        return model.eval()

    config = (
        Path(__file__).resolve().parents[3]
        / "models/twinflow_z_image_turbo/config.json"
    )
    run(load, config, __doc__, sampling_loop=sampling_loop)


if __name__ == "__main__":
    main()
