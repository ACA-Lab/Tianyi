"""Generate a portrait from the largest face in the reference image."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch_mlu  # noqa: F401
from diffusers import (
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPTextModel

from tianyi.models.image_to_image import read_requests
from tianyi.models.insightface_models import extract_pack
from tianyi.models.modelscope_files import download_files
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.photomaker_v2.face_port import (
    ArcFacePort,
    ScrfdPort,
    _align,
)
from tianyi.platforms.MLU_590.photomaker_v2.infer import set_precision

from .encoder import bind_clip_attention, project_face

CONFIG = Path(__file__).resolve().parents[3] / "models/arc2face/config.json"


def load_pipeline(config, checkpoint):
    encoder = CLIPTextModel.from_pretrained(
        checkpoint,
        subfolder="encoder",
        torch_dtype=torch.float16,
        attn_implementation="eager",
    )
    bind_clip_attention(encoder)
    unet = UNet2DConditionModel.from_pretrained(
        checkpoint, subfolder="arc2face", torch_dtype=torch.float16
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        download_files(**config["base"]),
        text_encoder=encoder,
        unet=unet,
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe.to("mlu:0")


def face_embedding(detector, recognizer, path):
    with Image.open(path) as source:
        bgr = np.asarray(source.convert("RGB"))[:, :, ::-1].copy()
    set_precision(conditioning=True)
    try:
        boxes, landmarks = detector.detect(bgr, det_size=(640, 640), threshold=0.5)
        if not len(boxes):
            raise ValueError(f"No conditioning face detected in {path}")
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        aligned = _align(bgr, landmarks[areas.argmax()])
        embedding = torch.as_tensor(
            recognizer.get_feat(aligned), dtype=torch.float16, device="mlu:0"
        )
    finally:
        set_precision(conditioning=False)
    return embedding / torch.norm(embedding, dim=1, keepdim=True)


@torch.inference_mode()
def generate(pipe, detector, recognizer, request, sampling):
    embedding = face_embedding(detector, recognizer, request["image"])
    prompt = project_face(pipe, embedding)
    noise, _ = normal_noise(request["seed"], 4 * 64 * 64)
    latents = torch.from_numpy(noise).reshape(1, 4, 64, 64).half().to(pipe.device)
    generator = torch.Generator(device=pipe.device).manual_seed(request["seed"])
    image = pipe(
        prompt_embeds=prompt, latents=latents, generator=generator, **sampling
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main():
    requests = read_requests(__doc__, prompt_required=False)
    config = json.loads(CONFIG.read_text())
    torch.set_num_threads(4)
    torch.manual_seed(42)
    set_precision(conditioning=False)
    checkpoint = Path(snapshot_download(**config["model"]))
    pipe = load_pipeline(config, checkpoint)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        name = "scrfd_10g_bnkps.onnx"
        extract_pack(root, "antelopev2", filenames={name})
        detector = ScrfdPort(root / "models/antelopev2" / name, "mlu:0")
        recognizer = ArcFacePort(checkpoint / "arcface.onnx", "mlu:0")
    for request in requests:
        generate(pipe, detector, recognizer, request, config["sampling"])


if __name__ == "__main__":
    main()
