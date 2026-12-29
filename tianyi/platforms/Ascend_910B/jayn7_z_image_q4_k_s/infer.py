"""Run the Z-Image Q4_K_S workflow on one Ascend 910B."""

from unittest.mock import patch

import torch

from tianyi.platforms.Ascend_910B.comfy_sd import cpu_sampling, main, sample_images


def cpu_decoder(ops):
    decode = ops.dequantize_tensor
    weights = {}

    def unpack(tensor, dtype=None, dequant_dtype=None):
        if not ops.is_quantized(tensor) or tensor.device.type == "cpu":
            return decode(tensor, dtype, dequant_dtype)

        # Keep the packed tensor alive so its address cannot be reused after offload.
        key = (
            tensor.device,
            tensor.data_ptr(),
            tensor.tensor_type,
            tuple(tensor.tensor_shape),
            dtype,
            dequant_dtype,
        )
        if key not in weights:
            value = decode(tensor.to("cpu"), dtype, dequant_dtype)
            if isinstance(value, ops.GGMLTensor):
                value = value.as_subclass(torch.Tensor)
            weights[key] = tensor, value.to(tensor.device)
        return weights[key][1]

    return unpack


@torch.inference_mode()
@cpu_sampling()
def render(graph, requests):
    import comfy.ldm.flux.math as flux
    import comfy.ldm.lumina.model as lumina
    import nodes
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage
    from gguf_nodes import ops
    from gguf_nodes.nodes import UnetLoaderGGUF

    with (
        patch.object(lumina, "apply_rope", flux._apply_rope),
        patch.object(flux, "apply_rope1", flux._apply_rope1),
        patch.object(ops, "dequantize_tensor", cpu_decoder(ops)),
    ):
        model = UnetLoaderGGUF().load_unet(**graph["9"]["inputs"])[0]
        clip = nodes.CLIPLoader().load_clip(**graph["7"]["inputs"])[0]
        vae = nodes.VAELoader().load_vae(**graph["4"]["inputs"])[0]
        shift = graph["11"]["inputs"]["shift"]
        model = ModelSamplingAuraFlow().patch_aura(model, shift)[0]
        sample_images(
            requests,
            model,
            clip,
            vae,
            negative_prompt=graph["3"]["inputs"]["text"],
            latent=graph["5"]["inputs"],
            sampler=graph["10"]["inputs"],
            make_latent=EmptySD3LatentImage.execute,
        )


if __name__ == "__main__":
    main(
        "jayn7_z_image_q4_k_s",
        render,
        extra_args=("--use-pytorch-cross-attention", "--disable-pinned-memory"),
    )
