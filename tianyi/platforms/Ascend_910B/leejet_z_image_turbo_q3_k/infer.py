"""Run Leejet Z-Image-Turbo Q3_K on one Ascend 910B."""

import torch

from tianyi.platforms.Ascend_910B.comfy_sd import main, sample_images
from tianyi.platforms.Ascend_910B.comfy_z_image import gguf_sampling


@torch.inference_mode()
@gguf_sampling()
def render(graph, requests):
    import nodes
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage

    from tianyi.models.leejet_z_image_turbo_q3_k.custom_nodes.z_image_gguf import (
        ZImageGGUF,
    )

    model = ZImageGGUF().load(**graph["1"]["inputs"])[0]
    clip = nodes.CLIPLoader().load_clip(**graph["2"]["inputs"])[0]
    vae = nodes.VAELoader().load_vae(**graph["3"]["inputs"])[0]
    sample_images(
        requests,
        model,
        clip,
        vae,
        negative_prompt=graph["5"]["inputs"]["text"],
        latent=graph["6"]["inputs"],
        sampler=graph["7"]["inputs"],
        make_latent=EmptySD3LatentImage.execute,
    )


if __name__ == "__main__":
    main(
        "leejet_z_image_turbo_q3_k",
        render,
        extra_args=("--use-pytorch-cross-attention", "--disable-pinned-memory"),
    )
