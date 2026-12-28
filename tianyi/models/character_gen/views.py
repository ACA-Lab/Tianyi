"""Generate the four CharacterGen views with the author's diffusion pipeline."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler
from omegaconf import OmegaConf
from PIL import Image
from torchvision.transforms import ToTensor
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

SOURCE = Path("/opt/tianyi/character-gen/2D_Stage")


def set_seed(seed, device="cuda"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    getattr(torch, device).manual_seed_all(seed)


def enable_reference_attention(unet, ref_unet):
    for network in (unet, ref_unet):
        network.enable_xformers_memory_efficient_attention()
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


def load_models(base, weights, config, device, *, configure=None):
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
    pose_guider = PoseGuider(noise_latent_channels=4).to(device)
    checkpoints = weights / "checkpoint"
    for network, file in (
        (pose_guider, "pytorch_model_1.bin"),
        (unet, "pytorch_model.bin"),
        (ref_unet, "pytorch_model_2.bin"),
    ):
        network.load_state_dict(
            torch.load(checkpoints / file, map_location="cpu", weights_only=True)
        )
    if configure is None:
        enable_reference_attention(unet, ref_unet)
    else:
        configure(text_encoder, image_encoder, vae, ref_unet, unet)
    for network in (text_encoder, image_encoder, vae, ref_unet, unet):
        network.to(device, dtype=torch.float16).eval().requires_grad_(False)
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


def prepare_image(path):
    with Image.open(path) as source:
        image = source.convert("RGBA")
    alpha = np.asarray(image)[..., 3]
    y, x = np.nonzero(alpha)
    image = image.crop((x.min(), y.min(), x.max(), y.max()))
    height = max(image.size)
    width = int(height / 3 * 2)
    canvas = Image.new("RGBA", (width, height))
    canvas.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
    rgba = (
        np.asarray(canvas.resize((512, 768), Image.Resampling.BICUBIC)).astype(
            np.float32
        )
        / 255
    )
    alpha = rgba[..., 3:4]
    rgb = rgba[..., :3] * alpha + np.float32(0.5) * (1 - alpha)
    return ToTensor()(rgb).unsqueeze(0)


def pose_conditions(device="cuda"):
    material = SOURCE / "material"
    metadata = json.loads((material / "pose.json").read_text())
    poses, cameras = [], []
    for values, file in metadata:
        camera = np.asarray(values).reshape(4, 4).T[:3, :4].reshape(-1)
        cameras.append(torch.from_numpy(camera))
        with Image.open(material / file) as image:
            pose = np.asarray(image.crop((128, 0, 640, 768))).astype(np.float32) / 255
            poses.append(ToTensor()(pose))
    return torch.stack(cameras)[None].to(
        device=device, dtype=torch.bfloat16
    ), torch.stack(poses).to(device)


def generate_views(
    image,
    base,
    weights,
    output,
    seed,
    steps,
    *,
    device="cuda",
    latents=None,
    configure=None,
):
    set_seed(seed, device)
    config = OmegaConf.load(SOURCE / "configs/infer.yaml")
    pipeline = load_models(base, weights, config, device, configure=configure)
    generator = torch.Generator(device=device).manual_seed(seed)
    set_seed(seed, device)
    cameras, poses = pose_conditions(device)
    input_image = prepare_image(image).to(device)
    prompt = "high quality, best quality"
    tokenizer = pipeline.tokenizer
    prompt_ids = tokenizer(
        prompt,
        max_length=tokenizer.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).input_ids[0]
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        result = pipeline(
            prompt=prompt,
            image=input_image.to(torch.bfloat16),
            generator=generator,
            latents=latents(generator) if latents else None,
            num_inference_steps=steps,
            camera_matrixs=cameras,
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


def main(*, device="cuda", latents=None, configure=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    generate_views(
        args.image,
        args.base,
        args.weights,
        args.output,
        args.seed,
        args.steps,
        device=device,
        latents=latents,
        configure=configure,
    )


if __name__ == "__main__":
    main()
