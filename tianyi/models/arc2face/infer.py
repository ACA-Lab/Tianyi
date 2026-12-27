"""Generate one image conditioned on the largest face in a reference portrait."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from arc2face import CLIPTextModelWrapper, project_face_embs
from diffusers import (
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.arc2face.face_analysis import largest_face, load_detector
from tianyi.models.image_to_image import read_requests
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, checkpoint, device="cuda"):
    base = download_files(**config["base"])
    encoder = CLIPTextModelWrapper.from_pretrained(
        checkpoint, subfolder="encoder", torch_dtype=torch.float16
    )
    unet = UNet2DConditionModel.from_pretrained(
        checkpoint, subfolder="arc2face", torch_dtype=torch.float16
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        base,
        text_encoder=encoder,
        unet=unet,
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe.to(device)


def generate(pipe, detector, request, sampling, noise=None):
    with Image.open(request["image"]) as source:
        bgr = np.asarray(source.convert("RGB"))[:, :, ::-1].copy()
    faces = detector.get(bgr)
    if not faces:
        raise ValueError(f"No conditioning face detected in {request['image']}")
    embedding = torch.as_tensor(
        largest_face(faces).embedding, dtype=torch.float16, device=pipe.device
    )[None]
    embedding = embedding / torch.norm(embedding, dim=1, keepdim=True)
    prompt = project_face_embs(pipe, embedding)
    if noise is None:
        random_inputs = {
            "generator": torch.Generator(device=pipe.device).manual_seed(
                request["seed"]
            )
        }
    else:
        random_inputs = {"latents": noise(request["seed"])}
    with torch.inference_mode():
        image = pipe(prompt_embeds=prompt, **random_inputs, **sampling).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main(*, device="cuda", noise=None, cpu_detector=False):
    requests = read_requests(__doc__, prompt_required=False)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(4)
    torch.manual_seed(42)
    checkpoint = Path(snapshot_download(**config["model"]))
    pipe = load_pipeline(config, checkpoint, device)
    with TemporaryDirectory(prefix="arc2face-") as directory:
        detector = load_detector(
            Path(directory), checkpoint / "arcface.onnx", cpu=cpu_detector
        )
        for request in requests:
            generate(pipe, detector, request, config["sampling"], noise)


if __name__ == "__main__":
    main()
