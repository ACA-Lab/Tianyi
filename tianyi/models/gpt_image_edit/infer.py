"""Edit an image with GPT-Image-Edit on three A100 GPUs."""

import io
import json
import sys
import tarfile
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, set_seed

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files

ROOT = Path(__file__).resolve().parent
DEVICES = tuple(map(torch.device, ("cuda:0", "cuda:1", "cuda:2")))


def prepare_source(url, directory):
    with urlopen(url, timeout=60) as response:
        source = io.BytesIO(response.read())
    with tarfile.open(fileobj=source, mode="r:gz") as archive:
        for member in archive:
            path = Path(member.name)
            if (
                member.isfile()
                and path.parts[1:2] == ("univa",)
                and path.suffix == ".py"
            ):
                local = directory.joinpath(*path.parts[1:])
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(archive.extractfile(member).read())


def load_model(config, attn_implementation):
    from univa.models.qwen2p5vl.modeling_univa_qwen2p5vl import (
        UnivaQwen2p5VLForConditionalGeneration,
    )

    checkpoint = (
        Path(
            snapshot_download(
                **config["checkpoint"],
                allow_patterns=["final_checkpoint/*"],
                ignore_patterns=["final_checkpoint/task_head_final.pt"],
            )
        )
        / "final_checkpoint"
    )
    model = UnivaQwen2p5VLForConditionalGeneration.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    return checkpoint, model


def vision_modules(model):
    return (
        model.visual,
        model.model,
        model.lm_head,
        model.denoise_tower.denoise_projector,
    )


def load_kontext(checkpoint, model):
    from univa.utils.flux_pipeline import FluxKontextPipeline

    processor = AutoProcessor.from_pretrained(
        checkpoint, min_pixels=448 * 448, max_pixels=448 * 448, local_files_only=True
    )

    kontext = json.loads((ROOT.parent / "kontext_dev/base.json").read_text())
    kontext["files"] = {
        name: digest
        for name, digest in kontext["files"].items()
        if not name.startswith("transformer/")
    }
    base = download_files(**kontext)
    pipe = FluxKontextPipeline.from_pretrained(
        base,
        transformer=model.denoise_tower.denoiser,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    return processor, pipe


def load_pipeline(config, source_dir, *, devices=DEVICES):
    vlm, text_device, diffusion = devices
    prepare_source(config["source"], source_dir)
    sys.path.insert(0, str(source_dir))

    set_seed(42)
    if vlm.type == "cuda":
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    checkpoint, model = load_model(config, "flash_attention_2")
    for component in vision_modules(model):
        component.to(vlm)
    model.denoise_tower.denoiser.to(diffusion)
    processor, pipe = load_kontext(checkpoint, model)
    pipe.vae.to(diffusion)
    text_encoders = [
        pipe.text_encoder.to(text_device),
        pipe.text_encoder_2.to(text_device),
    ]
    tokenizers = [pipe.tokenizer, pipe.tokenizer_2]
    pipe.text_encoder = None
    pipe.text_encoder_2 = None
    if pipe._execution_device != diffusion:
        raise RuntimeError("FLUX denoising must run on the third device")
    return model, processor, pipe, text_encoders, tokenizers


def vision_embeddings(model, processor, prompt, path, device):
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "image": path,
                    "min_pixels": 448 * 448,
                    "max_pixels": 448 * 448,
                },
            ],
        }
    ]
    template = processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )
    delimiter = "<|im_end|>\n"
    text = delimiter.join(template.split(delimiter)[1:])
    images, videos = process_vision_info(conversation)
    inputs = processor(
        text=[text], images=images, videos=videos, padding=True, return_tensors="pt"
    ).to(device)
    return model(
        inputs.input_ids,
        pixel_values=inputs.pixel_values,
        attention_mask=inputs.attention_mask,
        image_grid_thw=inputs.image_grid_thw,
        output_type="denoise_embeds",
    )


def condition_image(path, device):
    from univa.utils.anyres_util import dynamic_resize

    with Image.open(path) as source:
        width, height = source.size
        image = (
            torch.tensor(np.array(source.convert("RGB")), dtype=torch.float32) / 255.0
        )
    image = ((image.permute(2, 0, 1) - 0.5) / 0.5).unsqueeze(0).to(device)
    height, width = dynamic_resize(
        height, width, "any_11ratio", anchor_pixels=1024 * 1024
    )
    return image, height, width


@torch.inference_mode()
def edit(components, request, sampling, *, devices=DEVICES):
    vlm, text_device, diffusion = devices
    from univa.utils.denoiser_prompt_embedding_flux import encode_prompt

    model, processor, pipe, text_encoders, tokenizers = components
    prompt = request["prompt"]
    path = str(request["image"])
    vlm_embeddings = vision_embeddings(model, processor, prompt, path, vlm)
    prompt_embeddings, pooled = encode_prompt(
        text_encoders, tokenizers, prompt, 256, text_device, 1
    )
    prompt_embeddings = torch.cat(
        [vlm_embeddings.to(diffusion), prompt_embeddings.to(diffusion)], dim=1
    )

    image, height, width = condition_image(path, diffusion)
    result = pipe(
        image=image,
        prompt_embeds=prompt_embeddings,
        pooled_prompt_embeds=pooled.to(diffusion),
        height=height,
        width=width,
        generator=torch.Generator(diffusion).manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    target = Path(request["output"])
    target.parent.mkdir(parents=True, exist_ok=True)
    result.save(target)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="gpt-image-edit-") as work:
        load = partial(load_pipeline, source_dir=Path(work))
        run_cli(load, edit, ROOT / "config.json", __doc__)
