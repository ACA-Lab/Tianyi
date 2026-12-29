"""Run the Z-Image Q4_K_S workflow on one Ascend 910B."""

import torch

from tianyi.platforms.Ascend_910B.comfy_sd import main, sample_images
from tianyi.platforms.Ascend_910B.comfy_z_image import gguf_sampling


@torch.inference_mode()
@gguf_sampling()
def render(graph, requests):
    import nodes
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage
    from gguf_nodes.nodes import UnetLoaderGGUF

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
