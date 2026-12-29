"""Run both Z-Image Turbo AIO sampling passes on Ascend 910B."""

from unittest.mock import patch

import torch

from tianyi.platforms.Ascend_910B.comfy_sd import cpu_sampling, main, save_image
from tianyi.platforms.Ascend_910B.joyfox_qwen_meitu.fp8 import cast


@torch.inference_mode()
@cpu_sampling()
def render(graph, requests):
    import comfy.model_management as mm
    import nodes
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow

    cast_to = mm.cast_to

    # The text encoder casts its norm vectors outside ComfyUI's linear layers.
    def cast_vector(
        weight,
        dtype=None,
        device=None,
        non_blocking=False,
        copy=False,
        stream=None,
        r=None,
    ):
        if (
            weight.ndim == 1
            and weight.dtype == torch.float8_e4m3fn
            and weight.device.type == "npu"
            and dtype in (torch.float16, torch.bfloat16, torch.float32)
            and (device is None or device == weight.device)
            and stream is None
            and r is None
        ):
            return cast(weight, dtype)
        return cast_to(weight, dtype, device, non_blocking, copy, stream, r)

    model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(
        **graph["1"]["inputs"]
    )[:3]
    model = ModelSamplingAuraFlow().patch_aura(model, graph["5"]["inputs"]["shift"])[0]
    latent = nodes.EmptyLatentImage().generate(**graph["4"]["inputs"])[0]
    for request in requests:
        with patch.object(mm, "cast_to", cast_vector):
            positive = nodes.CLIPTextEncode().encode(clip, request["prompt"])[0]
        negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
        samples = latent
        for stage in ("6", "8"):
            if stage == "8":
                upscale = {**graph["7"]["inputs"], "samples": samples}
                samples = nodes.LatentUpscaleBy().upscale(**upscale)[0]
            options = dict(
                graph[stage]["inputs"],
                model=model,
                positive=positive,
                negative=negative,
                latent_image=samples,
                seed=request["seed"],
            )
            samples = nodes.KSampler().sample(**options)[0]
        save_image(vae, samples, request["output"])


if __name__ == "__main__":
    main(
        "z_image_turbo_aio", render, extra_args=("--disable-dynamic-vram",), fp32=False
    )
