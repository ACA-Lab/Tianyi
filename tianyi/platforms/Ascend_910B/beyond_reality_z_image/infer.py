"""Run Beyond Reality Super Z-Image 3.0 BF16 on Ascend 910B."""

import torch

from tianyi.platforms.Ascend_910B.comfy_sd import main, save_image
from tianyi.platforms.Ascend_910B.comfy_z_image import z_image_sampling


@torch.inference_mode()
@z_image_sampling()
def render(graph, requests):
    import nodes
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage

    model = nodes.UNETLoader().load_unet(**graph["1"]["inputs"])[0]
    shift = graph["7"]["inputs"]["shift"]
    model = ModelSamplingAuraFlow().patch_aura(model, shift)[0]
    clip = nodes.CLIPLoader().load_clip(**graph["2"]["inputs"])[0]
    sampler = graph["8"]["inputs"]
    vae = None
    for request in requests:
        positive = nodes.CLIPTextEncode().encode(clip, request["prompt"])[0]
        negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
        latent = EmptySD3LatentImage.execute(**graph["6"]["inputs"])[0]
        inputs = dict(
            sampler,
            model=model,
            positive=positive,
            negative=negative,
            latent_image=latent,
            seed=request["seed"],
        )
        samples = nodes.KSampler().sample(**inputs)[0]
        if vae is None:
            vae = nodes.VAELoader().load_vae(**graph["3"]["inputs"])[0]
        save_image(vae, samples, request["output"])


if __name__ == "__main__":
    main(
        "beyond_reality_z_image",
        render,
        extra_args=("--use-pytorch-cross-attention", "--disable-pinned-memory"),
    )
