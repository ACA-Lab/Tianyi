"""Generate images with InstantID using a reference face and text."""

from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from diffusers import ControlNetModel
from huggingface_hub import snapshot_download
from insightface.app import FaceAnalysis
from PIL import Image
from pipeline_stable_diffusion_xl_instantid import (
    StableDiffusionXLInstantIDPipeline,
    draw_kps,
)

from tianyi.models.image_to_image import run_cli
from tianyi.models.insightface_models import extract_pack
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, face_root, device="cuda"):
    extract_pack(face_root, "antelopev2")
    detector = FaceAnalysis(
        name="antelopev2",
        root=str(face_root),
        providers=["CPUExecutionProvider"],
        allowed_modules=["detection", "recognition"],
    )
    detector.prepare(ctx_id=-1, det_size=(640, 640))

    source = Path(snapshot_download(**config["checkpoint"]))
    controlnet = ControlNetModel.from_pretrained(
        source / "ControlNetModel", torch_dtype=torch.float16, local_files_only=True
    )
    pipe = StableDiffusionXLInstantIDPipeline.from_pretrained(
        download_files(**config["base"]),
        controlnet=controlnet,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to(device)
    pipe.load_ip_adapter_instantid(str(source / "ip-adapter.bin"))
    return pipe, detector


@lru_cache(maxsize=1)
def reference_face(detector, path, size):
    with Image.open(path) as source:
        image = source.convert("RGB").resize(size)
    faces = detector.get(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    if not faces:
        raise ValueError(f"No face detected in {path}")
    face = max(faces, key=lambda item: np.prod(item.bbox[2:] - item.bbox[:2]))
    return face.embedding, draw_kps(image, face.kps)


@torch.inference_mode()
def generate(runtime, request, sampling, *, latents=None):
    pipe, detector = runtime
    embedding, keypoints = reference_face(
        detector, request["image"], (sampling["width"], sampling["height"])
    )
    image = pipe(
        prompt=request["prompt"],
        image_embeds=embedding,
        image=keypoints,
        generator=torch.Generator("cuda").manual_seed(request["seed"])
        if latents is None
        else None,
        latents=latents,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


def main(*, loader=load_pipeline, generate_image=generate):
    with TemporaryDirectory(prefix="instantid-") as directory:
        run_cli(
            partial(loader, face_root=Path(directory)),
            generate_image,
            Path(__file__).with_name("config.json"),
            __doc__,
        )


if __name__ == "__main__":
    main()
