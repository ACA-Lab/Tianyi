"""Generate four CharacterGen views with native PyTorch attention on MetaX C500."""

import argparse
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler
from omegaconf import OmegaConf
from torchvision.utils import save_image
from transformers import (
    CLIPImageProcessor,
    CLIPTextModel,
    CLIPTokenizer,
    CLIPVisionModelWithProjection,
)
from tuneavideo.models.PoseGuider import PoseGuider
from tuneavideo.models.refunet import ReferenceOnlyAttnProc
from tuneavideo.models.unet_mv2d_condition import UNetMV2DConditionModel
from tuneavideo.models.unet_mv2d_ref import UNetMV2DRefModel
from tuneavideo.pipelines.pipeline_tuneavideo import TuneAVideoPipeline

from tianyi.models.character_gen.views import (
    SOURCE,
    pose_conditions,
    prepare_image,
    set_seed,
)


def causal_mask(module, args, kwargs):
    # MACA's fused CLIP attention can let later tokens affect the first token.
    mask = kwargs["causal_attention_mask"]
    kwargs["causal_attention_mask"] = torch.full_like(
        mask, torch.finfo(mask.dtype).min
    ).triu(1)
    return args, kwargs


def load_models(base, weights, config):
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder")
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        weights / "image_encoder"
    )
    feature_extractor = CLIPImageProcessor()
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae")
    options = OmegaConf.to_container(config.unet_from_pretrained_kwargs, resolve=True)
    options.update(subfolder="unet", local_crossattn=True)
    unet = UNetMV2DConditionModel.from_pretrained_2d(base, **options)
    ref_unet = UNetMV2DRefModel.from_pretrained_2d(base, **options)
    pose_guider = PoseGuider(noise_latent_channels=4).cuda()
    checkpoints = weights / "checkpoint"
    for network, file in (
        (pose_guider, "pytorch_model_1.bin"),
        (unet, "pytorch_model.bin"),
        (ref_unet, "pytorch_model_2.bin"),
    ):
        network.load_state_dict(
            torch.load(checkpoints / file, map_location="cpu", weights_only=True)
        )
    for network in (unet, ref_unet):
        for name, layer in list(network.named_modules()):
            if hasattr(layer, "processor") and not isinstance(
                layer.processor, ReferenceOnlyAttnProc
            ):
                # The reference UNet writes attention state that the generating UNet reads.
                layer.set_processor(
                    ReferenceOnlyAttnProc(
                        layer.processor,
                        enabled=name.endswith(".attn1"),
                        name=f"{name}.processor",
                    )
                )
    for network in (text_encoder, image_encoder, vae, ref_unet, unet):
        network.to("cuda", dtype=torch.float16).eval().requires_grad_(False)
    text_encoder.config._attn_implementation = "eager"
    for layer in text_encoder.text_model.encoder.layers:
        layer.self_attn.register_forward_pre_hook(causal_mask, with_kwargs=True)
    scheduler = DDIMScheduler.from_pretrained(base, subfolder="scheduler")
    pipeline = TuneAVideoPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        ref_unet=ref_unet,
        feature_extractor=feature_extractor,
        image_encoder=image_encoder,
        scheduler=scheduler,
    )
    pipeline.enable_vae_slicing()
    return pipeline


def generate_views(image, base, weights, output, seed, steps):
    set_seed(seed)
    config = OmegaConf.load(SOURCE / "configs/infer.yaml")
    pipeline = load_models(base, weights, config)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    set_seed(seed)
    cameras, poses = pose_conditions()
    input_image = prepare_image(image).cuda()
    prompt = "high quality, best quality"
    tokenizer = pipeline.tokenizer
    prompt_ids = tokenizer(
        prompt,
        max_length=tokenizer.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).input_ids[0]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        result = pipeline(
            prompt=prompt,
            image=input_image.to(torch.bfloat16),
            generator=generator,
            num_inference_steps=steps,
            camera_matrixs=cameras.to(torch.bfloat16),
            prompt_ids=prompt_ids,
            height=768,
            width=512,
            unet_condition_type=config.unet_condition_type,
            pose_image=poses,
            use_noise=config.use_noise,
            use_shifted_noise=config.use_shifted_noise,
            **config.validation,
        ).videos
    output.mkdir(parents=True, exist_ok=True)
    for index, view in enumerate(result[0].permute(1, 0, 2, 3)):
        save_image(view, output / f"view_{index}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    generate_views(
        args.image, args.base, args.weights, args.output, args.seed, args.steps
    )


if __name__ == "__main__":
    main()
