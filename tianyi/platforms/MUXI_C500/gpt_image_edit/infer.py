"""Edit an image with GPT-Image-Edit on one MetaX C500."""

import torch
from transformers import set_seed

from tianyi.models.gpt_image_edit import infer
from tianyi.models.image_to_image import run_cli

DEVICE = torch.device("cuda:0")


def load_pipeline(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    checkpoint, model = infer.load_model(config, "sdpa")
    processor, pipe = infer.load_kontext(checkpoint, model)
    text_encoders = (pipe.text_encoder, pipe.text_encoder_2)
    tokenizers = (pipe.tokenizer, pipe.tokenizer_2)
    pipe.text_encoder = pipe.text_encoder_2 = None
    return model, processor, pipe, text_encoders, tokenizers


def move(modules, device):
    for module in modules:
        module.to(device)


@torch.inference_mode()
def edit(components, request, sampling):
    from univa.utils.denoiser_prompt_embedding_flux import encode_prompt

    model, processor, pipe, text_encoders, tokenizers = components
    prompt, path = request["prompt"], str(request["image"])
    seed = request["seed"]
    set_seed(seed)

    # Run the vision encoder, text encoders, and denoiser in sequence on one card.
    vision = infer.vision_modules(model)
    move(vision, DEVICE)
    vision_features = infer.vision_embeddings(model, processor, prompt, path, DEVICE)
    move(vision, "cpu")
    torch.cuda.empty_cache()

    move(text_encoders, DEVICE)
    text_features, pooled = encode_prompt(
        text_encoders, tokenizers, prompt, 256, DEVICE, 1
    )
    embeddings = torch.cat([vision_features, text_features], dim=1)
    move(text_encoders, "cpu")
    torch.cuda.empty_cache()

    denoiser = (pipe.transformer, pipe.vae)
    move(denoiser, DEVICE)
    image, height, width = infer.condition_image(path, DEVICE)
    result = pipe(
        image=image,
        prompt_embeds=embeddings,
        pooled_prompt_embeds=pooled,
        height=height,
        width=width,
        generator=torch.Generator(DEVICE).manual_seed(seed),
        **sampling,
    ).images[0]
    move(denoiser, "cpu")
    torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    run_cli(load_pipeline, edit, infer.ROOT / "config.json", __doc__)
