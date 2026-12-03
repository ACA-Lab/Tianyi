"""Sample and decode images with the native ComfyUI Anima nodes."""

from PIL import Image


def generate(
    pipeline,
    prompt,
    *,
    seed,
    width,
    height,
    num_inference_steps,
    guidance_scale,
    negative_prompt,
    sampler,
    scheduler,
):
    from nodes import CLIPTextEncode, EmptyLatentImage, KSampler, VAEDecode

    diffusion, clip, vae = pipeline
    encode = CLIPTextEncode()
    (positive,) = encode.encode(clip, prompt)
    (negative,) = encode.encode(clip, negative_prompt)
    (latent,) = EmptyLatentImage().generate(width, height, 1)
    (samples,) = KSampler().sample(
        diffusion,
        seed,
        num_inference_steps,
        guidance_scale,
        sampler,
        scheduler,
        positive,
        negative,
        latent,
        1.0,
    )
    (image,) = VAEDecode().decode(vae, samples)
    pixels = (image[0].detach().clamp(0, 1).cpu().numpy() * 255).round().astype("uint8")
    return Image.fromarray(pixels)
