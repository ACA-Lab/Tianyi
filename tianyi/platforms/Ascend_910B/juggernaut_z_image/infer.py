"""Run Juggernaut Z-Image V1 on Ascend 910B."""

import torch

from tianyi.platforms.Ascend_910B.comfy_sd import cpu_sampling, main, sample_images


@torch.inference_mode()
@cpu_sampling()
def render(graph, requests):
    import nodes
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage

    model = nodes.UNETLoader().load_unet(**graph["1"]["inputs"])[0]
    clip = nodes.CLIPLoader().load_clip(**graph["2"]["inputs"])[0]
    model = ModelSamplingAuraFlow().patch_aura(model, graph["3"]["inputs"]["shift"])[0]
    vae = nodes.VAELoader().load_vae(**graph["8"]["inputs"])[0]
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
        "juggernaut_z_image", render, extra_args=("--disable-dynamic-vram",), fp32=False
    )
