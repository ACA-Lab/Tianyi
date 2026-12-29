"""Condition Allegro TI2V on the first frame of a clip."""

import json
from pathlib import Path

import imageio.v2 as imageio
import torch
from diffusers import EulerAncestralDiscreteScheduler
from huggingface_hub import snapshot_download
from single_inference_ti2v import (
    AllegroAutoencoderKL3D,
    AllegroTI2VPipeline,
    AllegroTransformerTI2V3DModel,
    preprocess_images,
    prompt_formatting,
)
from transformers import T5EncoderModel, T5Tokenizer

from tianyi.models.video_diffusion import read_requests


def load_pipeline(checkpoint, device="cuda:0", *, offload=True):
    source = Path(snapshot_download(**checkpoint))
    pipe = AllegroTI2VPipeline(
        vae=AllegroAutoencoderKL3D.from_pretrained(
            source / "vae", torch_dtype=torch.float32
        ).eval(),
        text_encoder=T5EncoderModel.from_pretrained(
            source / "text_encoder", torch_dtype=torch.bfloat16
        ).eval(),
        tokenizer=T5Tokenizer.from_pretrained(source / "tokenizer"),
        transformer=AllegroTransformerTI2V3DModel.from_pretrained(
            source / "transformer", torch_dtype=torch.bfloat16
        ).eval(),
        scheduler=EulerAncestralDiscreteScheduler(),
    )
    pipe.to(device)
    if offload:
        pipe.enable_sequential_cpu_offload(device=device)
    return pipe


@torch.inference_mode()
def main(device="cuda:0", *, offload=True, generator_device=None):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(8)
    pipe = load_pipeline(config["checkpoint"], device, offload=offload)
    sampling = config["sampling"]
    for row in requests:
        condition = preprocess_images(
            str(row["image"]),
            "",
            sampling["height"],
            sampling["width"],
            device,
            torch.bfloat16,
        )
        prompt = prompt_formatting(row["prompt"], config["prompt_template"])
        generator = torch.Generator(generator_device or device).manual_seed(row["seed"])
        frames = pipe(prompt, generator=generator, **condition, **sampling).video[0]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(
            str(output), frames, fps=config["fps"], quality=config["video_quality"]
        )


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main("cuda:0")
