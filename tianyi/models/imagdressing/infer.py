"""Dress a person in a reference garment using IMAGDressing-v1 inpainting."""

from pathlib import Path
from types import SimpleNamespace

import inference_IMAGdressing_controlnetinpainting as author
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torchvision import transforms

from tianyi.models.image_to_image import run_cli

TO_GARMENT_TENSOR = transforms.Compose(
    [
        transforms.Resize(
            [640, 512], interpolation=transforms.InterpolationMode.BILINEAR
        ),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ]
)


def load_pipeline(config, *, device="cuda:0"):
    weights = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=[
                "IMAGDressing-v1_512.pt",
                "image_encoder/*",
                "sd-vae-ft-mse/*",
                "text_encoder/*",
                "tokenizer/*",
                "unet/*",
            ],
        )
    )
    controlnet = snapshot_download(
        **config["controlnet"],
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    preprocessors = Path(
        snapshot_download(
            **config["preprocessors"],
            allow_patterns=[
                "humanparsing/*.onnx",
                "openpose/ckpts/body_pose_model.pth",
            ],
        )
    )
    checkpoint_dir = Path(author.__file__).parent / "ckpt"
    checkpoint_dir.symlink_to(preprocessors, target_is_directory=True)
    pipeline, _ = author.prepare(
        SimpleNamespace(
            model_ckpt=weights / "IMAGDressing-v1_512.pt",
            component_root=weights,
            controlnet_root=controlnet,
            device=device,
        )
    )
    return pipeline, author.Parsing(0), author.OpenPose(0), author.CLIPImageProcessor()


def edit(components, request, sampling, *, generator_device="cuda:0"):
    pipeline, parsing, openpose, clip_processor = components
    person_file, garment_file = request["image"]
    person = author.load_image(str(person_file))
    with Image.open(garment_file) as image:
        garment = author.resize_img(image.convert("RGB"))
    pose_input = person.resize((384, 512))
    pose = openpose(pose_input)
    parsed, _ = parsing(pose_input)
    mask, _ = author.get_mask_location("hd", "upper_body", parsed, pose)
    person, mask = person.resize((512, 512)), mask.resize((512, 512))
    control = author.make_inpaint_condition(person, mask)
    generator = torch.Generator(device=generator_device).manual_seed(request["seed"])
    result = pipeline(
        ref_image=TO_GARMENT_TENSOR(garment).unsqueeze(0),
        ref_clip_image=clip_processor(images=garment, return_tensors="pt").pixel_values,
        null_prompt="",
        image=person,
        mask_image=mask,
        control_image=control,
        num_images_per_prompt=1,
        generator=generator,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
        prompt_required=False,
    )
