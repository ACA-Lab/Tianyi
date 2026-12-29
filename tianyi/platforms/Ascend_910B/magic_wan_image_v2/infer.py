"""Generate a single frame with Magic Wan Image V2 on Ascend 910B."""

from unittest.mock import patch

import torch

from tianyi.platforms.Ascend_910B.comfy_sd import main, sample_images
from tianyi.platforms.Ascend_910B.joyfox_qwen_meitu.fp8 import cast


@torch.inference_mode()
def render(graph, requests):
    import comfy.model_management as mm
    import nodes
    from comfy_extras.nodes_hunyuan import EmptyHunyuanLatentVideo
    from comfy_extras.nodes_model_advanced import ModelSamplingSD3

    inputs = {key: node["inputs"] for key, node in graph.items()}
    clip = nodes.CLIPLoader().load_clip(**inputs["2"])[0]
    with patch.object(mm, "unet_dtype", lambda **_: torch.float8_e4m3fn):
        model = nodes.UNETLoader().load_unet(**inputs["1"])[0]
    vae = nodes.VAELoader().load_vae(**inputs["3"])[0]
    model = ModelSamplingSD3().patch(model, inputs["7"]["shift"])[0]

    # Wan reads block and head modulation outside ComfyUI's linear layers.
    native_cast = mm.cast_to

    def cast_to(weight, dtype=None, device=None, *args, **kwargs):
        if (
            weight.dtype == torch.float8_e4m3fn
            and dtype == torch.float16
            and device is not None
            and torch.device(device).type == "npu"
            and weight.shape in ((1, 6, 5120), (1, 2, 5120))
        ):
            return cast(native_cast(weight, None, device, *args, **kwargs), dtype)
        return native_cast(weight, dtype, device, *args, **kwargs)

    with (
        patch.object(mm, "cast_to", cast_to),
        patch.object(mm, "supports_fp64", lambda device=None: False),
    ):
        sample_images(
            requests,
            model,
            clip,
            vae,
            negative_prompt=inputs["5"]["text"],
            latent=inputs["6"],
            sampler=inputs["8"],
            make_latent=EmptyHunyuanLatentVideo.execute,
        )


if __name__ == "__main__":
    main("magic_wan_image_v2", render)
