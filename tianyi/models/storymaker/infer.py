"""Generate a portrait from a face, clothing mask, and prompt with StoryMaker."""

import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from diffusers import UniPCMultistepScheduler
from huggingface_hub import hf_hub_download, snapshot_download
from insightface.app import FaceAnalysis
from PIL import Image
from pipeline_sdxl_storymaker import StableDiffusionXLStoryMakerPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.insightface_models import extract_pack
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda", face_files=None):
    torch.set_num_threads(8)
    base_config = Path(__file__).resolve().parent.parent / "photomaker_sdxl.json"
    base = download_files(**json.loads(base_config.read_text()))
    encoder = snapshot_download(**config["image_encoder"])
    adapter = hf_hub_download(**config["adapter"])
    pipe = StableDiffusionXLStoryMakerPipeline.from_pretrained(
        base,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to(device, dtype=torch.float16)
    sampling = config["sampling"]
    pipe.load_storymaker_adapter(
        encoder,
        adapter,
        scale=sampling["ip_adapter_scale"],
        lora_scale=sampling["lora_scale"],
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    pack = config["face_model"]
    with TemporaryDirectory() as directory:
        extract_pack(Path(directory), pack, filenames=face_files)
        detector = FaceAnalysis(
            name=pack,
            root=directory,
            providers=["CPUExecutionProvider"],
            allowed_modules=None if face_files else ["detection", "recognition"],
        )
        detector.prepare(ctx_id=-1, det_size=(640, 640))
    return pipe, detector


@lru_cache(maxsize=1)
def face_reference(detector, path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    faces = detector.get(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    if not faces:
        raise ValueError(f"No face detected in {path}")
    face = max(faces, key=lambda item: np.prod(item.bbox[2:] - item.bbox[:2]))
    return image, face


@torch.inference_mode()
def generate(runtime, request, sampling, *, device="cuda"):
    pipe, detector = runtime
    image, face = face_reference(detector, request["image"])
    with Image.open(request["mask"]) as source:
        mask = source.convert("RGB")
    result = pipe(
        image=image,
        mask_image=mask,
        face_info=face,
        prompt=request["prompt"],
        generator=torch.Generator(device).manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
