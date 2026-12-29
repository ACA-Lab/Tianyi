"""Sample Unsloth Z-Image Q8_0 on one Ascend 910B."""

import torch

from tianyi.platforms.Ascend_910B.comfy_sd import cpu_sampling, main, sample_images
from tianyi.platforms.Ascend_910B.unsloth_z_image_q8.weights import resident_weights


@torch.no_grad()
def render(graph, requests):
    import nodes
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage
    from gguf_nodes.nodes import UnetLoaderGGUF

    inputs = {key: node["inputs"] for key, node in graph.items()}
    with cpu_sampling(), resident_weights():
        model = UnetLoaderGGUF().load_unet(**inputs["1"])[0]
        clip = nodes.CLIPLoader().load_clip(**inputs["2"])[0]
        vae = nodes.VAELoader().load_vae(**inputs["3"])[0]
        sample_images(
            requests,
            model,
            clip,
            vae,
            negative_prompt=inputs["5"]["text"],
            latent=inputs["6"],
            sampler=inputs["7"],
            make_latent=EmptySD3LatentImage.execute,
        )


if __name__ == "__main__":
    main(
        "unsloth_z_image_q8",
        render,
        extra_args=("--disable-dynamic-vram",),
        fp32=False,
    )
