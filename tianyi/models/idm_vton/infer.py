"""Transfer a reference garment using IDM-VTON."""

from contextlib import ExitStack
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDPMScheduler
from huggingface_hub import snapshot_download
from PIL import Image
from src.tryon_pipeline import StableDiffusionXLInpaintPipeline
from src.unet_hacked_garmnet import UNet2DConditionModel as GarmentUNet
from src.unet_hacked_tryon import UNet2DConditionModel as TryOnUNet
from torchvision import transforms
from transformers import (
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    CLIPVisionModelWithProjection,
)

from tianyi.models.image_to_image import run_cli

SIZE = (768, 1024)
NEGATIVE_PROMPT = ["monochrome, lowres, bad anatomy, worst quality, low quality"]
TO_TENSOR = transforms.ToTensor()
NORMALIZE = transforms.Compose([TO_TENSOR, transforms.Normalize([0.5], [0.5])])


def load_pipeline(config, *, device="cuda"):
    root = snapshot_download(
        **config["checkpoint"],
        allow_patterns=[
            "model_index.json",
            "image_encoder/*",
            "scheduler/*",
            "text_encoder*/*",
            "tokenizer*/*",
            "unet*/*",
            "vae/*",
        ],
    )
    dtype = torch.float16
    components = {
        "unet": TryOnUNet,
        "vae": AutoencoderKL,
        "image_encoder": CLIPVisionModelWithProjection,
        "unet_encoder": GarmentUNet,
        "text_encoder": CLIPTextModel,
        "text_encoder_2": CLIPTextModelWithProjection,
    }
    models = {
        name: cls.from_pretrained(
            root, subfolder=name, torch_dtype=dtype
        ).requires_grad_(False)
        for name, cls in components.items()
    }
    models["unet_encoder"].to(device, dtype).eval()
    models["unet"].eval()
    tokenizer = AutoTokenizer.from_pretrained(
        root, subfolder="tokenizer", use_fast=False
    )
    tokenizer_2 = AutoTokenizer.from_pretrained(
        root, subfolder="tokenizer_2", use_fast=False
    )
    return StableDiffusionXLInpaintPipeline.from_pretrained(
        root,
        **models,
        feature_extractor=CLIPImageProcessor(),
        tokenizer=tokenizer,
        tokenizer_2=tokenizer_2,
        scheduler=DDPMScheduler.from_pretrained(root, subfolder="scheduler"),
        torch_dtype=dtype,
    ).to(device)


def edit(pipe, request, sampling):
    with ExitStack() as stack:
        person, garment, mask, pose = [
            stack.enter_context(Image.open(path)) for path in request["image"]
        ]
        image = NORMALIZE(person.convert("RGB").resize(SIZE)).unsqueeze(0)
        pose_tensor = NORMALIZE(pose.convert("RGB")).unsqueeze(0)
        mask_tensor = TO_TENSOR(mask.convert("L").resize(SIZE))[:1].unsqueeze(0)
        garment = garment.convert("RGB")
    cloth = NORMALIZE(garment).unsqueeze(0).to(pipe.device)
    image_embeds = pipe.feature_extractor(
        images=garment, return_tensors="pt"
    ).pixel_values
    description = request.get("garment_description", request["prompt"])
    generator = torch.Generator(pipe.device).manual_seed(request["seed"])
    with torch.inference_mode(), torch.autocast(pipe.device.type, dtype=torch.float16):
        prompt, negative, pooled, negative_pooled = pipe.encode_prompt(
            [f"model is wearing a {description}"],
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt=NEGATIVE_PROMPT,
        )
        cloth_prompt, _, _, _ = pipe.encode_prompt(
            [f"a photo of {description}"],
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
            negative_prompt=NEGATIVE_PROMPT,
        )
        result = pipe(
            prompt_embeds=prompt,
            negative_prompt_embeds=negative,
            pooled_prompt_embeds=pooled,
            negative_pooled_prompt_embeds=negative_pooled,
            generator=generator,
            strength=1.0,
            pose_img=pose_tensor,
            text_embeds_cloth=cloth_prompt,
            cloth=cloth,
            mask_image=mask_tensor,
            image=(image + 1.0) / 2.0,
            width=SIZE[0],
            height=SIZE[1],
            ip_adapter_image=image_embeds,
            **sampling,
        )[0][0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=4,
    )
